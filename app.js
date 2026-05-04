const $ = (id) => document.getElementById(id);
/*
 * Simulador O-RAN WebGPU
 * ------------------------------------------------------------
 * Este arquivo coordena a aplicação no navegador:
 * - lê os parâmetros da aba Setup;
 * - prepara estações base (BSs), usuários (UEs) e perfis de tráfego;
 * - executa cálculos paralelos em WebGPU para movimento, RSRP e SINR;
 * - mantém na CPU os estados discretos de conexão, PRB, handover,
 *   ping-pong, RLF, bloqueio, RIC/xApps, métricas e exportação CSV;
 * - desenha a topologia, cobertura RX, antenas e UEs no canvas.
 */
/* Helpers de DOM: centralizam leitura segura de campos e escrita de textos. */
const valueOf = (id, fallback = 0) => {
  const el = $(id);
  const value = el ? Number(el.value) : fallback;
  return Number.isFinite(value) ? value : fallback;
};
const checkedOf = (id, fallback = false) => $(id)?.checked ?? fallback;
const setText = (id, value) => {
  const el = $(id);
  if (el) el.textContent = value;
};
const canvasEl = () => $("simulation-canvas") || $("canvas");
/* Constantes de geometria, capacidade de rádio e área operacional. */
const TAU = Math.PI * 2;
const TOTAL_PRBS = 111;
const POLY = [
  [-2000, 1000],
  [-800, 3400],
  [-200, 4000],
  [2200, 4000],
  [2800, 3400],
  [3800, 1000],
  [2800, -1400],
  [2200, -2000],
  [-200, -2000],
  [-800, -1400],
];
/*
 * Kernel WGSL executado pela GPU.
 *
 * Cada invocação processa um UE:
 * 1. atualiza a posição com velocidade, direção e mudança aleatória;
 * 2. calcula o sinal recebido de cada BS com pathloss UMa simplificado;
 * 3. escolhe a melhor BS usando RSRP + CIO;
 * 4. calcula SINR considerando interferência das demais BSs e ruído.
 *
 * A CPU usa esse resultado para as decisões discretas de conexão,
 * handover, RLF e alocação de PRBs.
 */
const WGSL = `
struct Params { nUsers:u32,nBs:u32,dt:f32,time:f32,txPower:f32,freqGhz:f32,ueHeight:f32,bsHeight:f32,extraLoss:f32,bandwidth:f32,noiseFigure:f32,seed:u32,dirProb:f32,pad0:f32,pad1:f32,pad2:f32 };
@group(0) @binding(0) var<storage,read_write> ue:array<vec4<f32>>; // x,y,speed,dir
@group(0) @binding(1) var<storage,read> bs:array<vec4<f32>>; // x,y,tx,cio
@group(0) @binding(2) var<storage,read_write> out:array<vec4<f32>>; // best,rsrp,sinr,servingRsrp
@group(0) @binding(3) var<uniform> p:Params;
fn rand01(a:u32,b:u32)->f32{var x=a*747796405u+b*2891336453u+p.seed*277803737u;x=((x>>((x>>28u)+4u))^x)*277803737u;x=(x>>22u)^x;return f32(x)/4294967295.0;}
fn log10v(v:f32)->f32{return log(v)/log(10.0);}
fn dbmToMw(v:f32)->f32{return pow(10.0,v/10.0);} fn mwToDbm(v:f32)->f32{return 10.0*log10v(max(v,1e-30));}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x; if(i>=p.nUsers){return;} var u=ue[i];
 if(rand01(i,u32(p.time*1000.0))<p.dirProb){u.w=rand01(i+99u,u32(p.time*37.0))*6.2831853;}
 var nx=u.x+u.z*cos(u.w)*p.dt; var ny=u.y+u.z*sin(u.w)*p.dt;
 if(nx < -2100.0 || nx > 3900.0 || ny < -2100.0 || ny > 4100.0){u.w=rand01(i+37u,u32(p.time*113.0))*6.2831853;} else {u.x=nx;u.y=ny;} ue[i]=u;
 var best:u32=0u; var bestScore:f32=-1e9; var signalBest:f32=-1e9; var totalMw:f32=0.0; var rx:array<f32,64>;
 for(var j:u32=0u;j<p.nBs;j=j+1u){ let b=bs[j]; let dx=b.x-u.x; let dy=b.y-u.y; let d2=sqrt(dx*dx+dy*dy); let dh=p.bsHeight-p.ueHeight; let d3=max(sqrt(d2*d2+dh*dh),10.0); let pl=13.54+39.08*log10v(d3)+20.0*log10v(p.freqGhz)-0.6*(p.ueHeight-1.5); let r=b.z-pl-p.extraLoss; rx[j]=r; totalMw=totalMw+dbmToMw(r); let score=r+b.w; if(score>bestScore){bestScore=score;best=j;signalBest=r;} }
 let noise=dbmToMw(-174.0+10.0*log10v(p.bandwidth)+p.noiseFigure); let sig=dbmToMw(signalBest); let sinr=10.0*log10v(sig/max(totalMw-sig+noise,1e-30)); out[i]=vec4<f32>(f32(best),bestScore,sinr,signalBest);
}`;
/*
 * Camada de integração WebGPU.
 *
 * Esta classe encapsula:
 * - descoberta de adaptador/dispositivo WebGPU;
 * - criação dos buffers de UEs, BSs, parâmetros e saída;
 * - compilação do shader e criação do pipeline de compute;
 * - upload de dados para GPU;
 * - execução de cada passo lógico;
 * - leitura dos resultados de volta para a CPU.
 */
class Kernel {
  async init(maxUsers, maxBs) {
    if (!navigator.gpu)
      throw Error(
        "WebGPU indisponÃ­vel. Use Chrome/Edge recente com aceleraÃ§Ã£o de GPU.",
      );
    this.adapter = await navigator.gpu.requestAdapter();
    if (!this.adapter) throw Error("Adaptador WebGPU nÃ£o encontrado.");
    this.device = await this.adapter.requestDevice();
    const U = GPUBufferUsage;
    this.maxUsers = maxUsers;
    this.ue = this.device.createBuffer({
      size: maxUsers * 16,
      usage: U.STORAGE | U.COPY_DST | U.COPY_SRC,
    });
    this.bs = this.device.createBuffer({
      size: maxBs * 16,
      usage: U.STORAGE | U.COPY_DST,
    });
    this.out = this.device.createBuffer({
      size: maxUsers * 16,
      usage: U.STORAGE | U.COPY_SRC,
    });
    this.param = this.device.createBuffer({
      size: 64,
      usage: U.UNIFORM | U.COPY_DST,
    });
    this.read = this.device.createBuffer({
      size: maxUsers * 16,
      usage: U.MAP_READ | U.COPY_DST,
    });
    const mod = this.device.createShaderModule({
      code: WGSL,
    });
    this.pipe = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: mod,
        entryPoint: "main",
      },
    });
    this.bg = this.device.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: {
            buffer: this.ue,
          },
        },
        {
          binding: 1,
          resource: {
            buffer: this.bs,
          },
        },
        {
          binding: 2,
          resource: {
            buffer: this.out,
          },
        },
        {
          binding: 3,
          resource: {
            buffer: this.param,
          },
        },
      ],
    });
    return this.adapter.info || {};
  }
  upload(ue, bs) {
    this.device.queue.writeBuffer(this.ue, 0, ue);
    this.device.queue.writeBuffer(this.bs, 0, bs);
  }
  uploadBs(bs) {
    this.device.queue.writeBuffer(this.bs, 0, bs);
  }
  async step(p) {
    const u32 = new Uint32Array(16),
      f32 = new Float32Array(u32.buffer);
    u32[0] = p.nUsers;
    u32[1] = p.nBs;
    f32[2] = p.dt;
    f32[3] = p.time;
    f32[4] = p.txPower;
    f32[5] = p.freqGhz;
    f32[6] = p.ueHeight;
    f32[7] = p.bsHeight;
    f32[8] = p.extraLoss;
    f32[9] = p.bandwidth;
    f32[10] = 7;
    u32[11] = p.seed;
    f32[12] = p.dirProb;
    this.device.queue.writeBuffer(this.param, 0, u32.buffer);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(Math.ceil(p.nUsers / 128));
    pass.end();
    enc.copyBufferToBuffer(this.out, 0, this.read, 0, p.nUsers * 16);
    this.device.queue.submit([enc.finish()]);
    await this.read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(this.read.getMappedRange()).slice(
      0,
      p.nUsers * 4,
    );
    this.read.unmap();
    return data;
  }
  async readUe(n) {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.ue, 0, this.read, 0, n * 16);
    this.device.queue.submit([enc.finish()]);
    await this.read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(this.read.getMappedRange()).slice(0, n * 4);
    this.read.unmap();
    return data;
  }
}
/* PRNG determinístico: permite repetir cenários com a mesma semente. */
let rngSeed = 42;
function rand() {
  rngSeed = (1664525 * rngSeed + 1013904223) >>> 0;
  return rngSeed / 4294967296;
}
function normal(m, s, min = 0.1) {
  let u = 1 - rand(),
    v = 1 - rand();
  return Math.max(min, m + s * Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v));
}
/*
 * Utilitários espaciais.
 * `inside` testa se um ponto está dentro da área poligonal da simulação.
 * `randomPoint` sorteia posições iniciais dos UEs apenas dentro dessa área.
 */
function inside(x, y, poly = POLY) {
  let inn = false,
    j = poly.length - 1;
  for (let i = 0; i < poly.length; i++) {
    const [xi, yi] = poly[i],
      [xj, yj] = poly[j];
    if (yi > y != yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi)
      inn = !inn;
    j = i;
  }
  return inn;
}
function randomPoint() {
  while (true) {
    const x = -2000 + rand() * 5800,
      y = -2000 + rand() * 6000;
    if (inside(x, y)) return [x, y];
  }
}
/*
 * Gera BSs em uma grade hexagonal centrada no mapa.
 * Cada BS mantém estado local de carga, CIO, TTT, histerese e listas
 * recentes de HO/PP/RLF usadas pelos xApps.
 */
function makeBs(n, isd) {
  let coords = [],
    rings = 0;
  while (1 + 3 * rings * (rings + 1) < n) rings++;
  for (let q = -rings; q <= rings; q++)
    for (let r = -rings; r <= rings; r++) {
      const s = -q - r;
      if (Math.max(Math.abs(q), Math.abs(r), Math.abs(s)) <= rings)
        coords.push([
          1000 + isd * Math.sqrt(3) * (q + r / 2),
          1000 + isd * 1.5 * r,
        ]);
    }
  coords.sort(
    (a, b) =>
      (a[0] - 1000) ** 2 +
      (a[1] - 1000) ** 2 -
      ((b[0] - 1000) ** 2 + (b[1] - 1000) ** 2),
  );
  return coords.slice(0, n).map((p, i) => ({
    id: i,
    x: p[0],
    y: p[1],
    used: 0,
    cio: valueOf("default_cio_db", 0),
    ttt: valueOf("default_ttt_s", 0.064),
    hyst: valueOf("default_hysteresis_db", 0),
    ho: [],
    pp: [],
    rlf: [],
  }));
}
/*
 * Regras simplificadas dos xApps:
 * - MRO ajusta TTT/histerese com base em ping-pong e RLF.
 * - MLB ajusta CIO com base na carga.
 */
const chooseTtt = (r) =>
  r <= 0.2667
    ? 0.08
    : r <= 0.3333
      ? 0.1
      : r <= 0.4
        ? 0.128
        : r <= 0.4667
          ? 0.16
          : r <= 0.5333
            ? 0.256
            : r <= 0.6
              ? 0.32
              : r <= 0.6667
                ? 0.48
                : r <= 0.7333
                  ? 0.512
                  : r <= 0.8
                    ? 0.64
                    : r <= 0.8667
                      ? 1.024
                      : r <= 0.9333
                        ? 1.28
                        : 2.56;
const chooseHyst = (r) =>
  r <= 0.15
    ? 1
    : r <= 0.2
      ? 1.5
      : r <= 0.25
        ? 2
        : r <= 0.3
          ? 2.5
          : r <= 0.35
            ? 3
            : r <= 0.4
              ? 3.5
              : r <= 0.45
                ? 4
                : r <= 0.5
                  ? 4.5
                  : r <= 0.55
                    ? 5
                    : r <= 0.6
                      ? 5.5
                      : r <= 0.65
                        ? 6
                        : r <= 0.7
                          ? 6.5
                          : r <= 0.75
                            ? 7
                            : r <= 0.8
                              ? 7.5
                              : r <= 0.85
                                ? 8
                                : r <= 0.9
                                  ? 8.5
                                  : r <= 0.95
                                    ? 9
                                    : 9.5;
const chooseCio = (l) =>
  l <= 0.4545
    ? 0
    : l <= 0.5455
      ? 0.5
      : l <= 0.6364
        ? 1
        : l <= 0.7273
          ? 1.5
          : l <= 0.8182
            ? 2
            : l <= 0.9091
              ? 2.5
              : 3;
/* Estima PRBs necessários a partir de bitrate, SINR, largura de PRB e MIMO. */
function prbs(bitrate, sinr, p) {
  const se = Math.min(Math.log2(1 + 10 ** (sinr / 10)), 6);
  const per = p.prbBandwidth * se * p.mimoLayers;
  return per <= 1 ? TOTAL_PRBS + 1 : Math.ceil(bitrate / per);
}
function load(bs) {
  return bs.used / TOTAL_PRBS;
}
/* Estado principal da aplicação e controle do loop de animação. */
let kernel,
  sim = null,
  running = false,
  paused = false,
  raf = 0;
/* Realoca o kernel quando o cenário exige mais UEs/BSs que o buffer atual. */
async function ensureKernelCapacity(p) {
  const maxUsers = Math.max(10000, p.nUsers);
  const maxBs = Math.max(64, p.nBs);
  if (!kernel || kernel.maxUsers < maxUsers || kernel.maxBs < maxBs) {
    kernel = new Kernel();
    const info = await kernel.init(maxUsers, maxBs);
    setText("status-message", "WebGPU ativo " + (info.vendor || ""));
  }
}
/*
 * Lê todos os parâmetros do Setup e converte unidades para o modelo interno.
 * Ex.: MHz -> Hz/GHz, porcentagens -> frações, margens em dB somadas,
 * potência efetiva TX considerando ganhos/perdas de BS e UE.
 */
function params() {
  return {
    simTime: valueOf("sim_time", 600),
    dt: valueOf("dt", 0.05),
    nBs: valueOf("n_bs", 19),
    nUsers: valueOf("n_users", 380),
    usersPerBs: valueOf("users_per_bs", 20),
    isd: valueOf("inter_site_distance", 600),
    txPower:
      valueOf("bs_tx_power_dbm", 28) +
      valueOf("bs_antenna_gain_db", 2) -
      valueOf("bs_cable_loss_db", 2) +
      valueOf("ue_antenna_gain_db", 0) -
      valueOf("ue_cable_loss_db", 0),
    freqGhz: valueOf("center_freq_mhz", 2100) / 1000,
    bandwidth: valueOf("bandwidth_mhz", 20) * 1e6,
    subcarrierCount: valueOf("subcarrier_count", 12),
    subcarrierSpacing: valueOf("subcarrier_spacing_khz", 15) * 1e3,
    prbBandwidth:
      valueOf("subcarrier_count", 12) *
      valueOf("subcarrier_spacing_khz", 15) *
      1e3,
    rxSens:
      valueOf("ue_rx_sensitivity_dbm", -80) -
      valueOf("ue_rx_sensitivity_margin_db", 0),
    cmf: $("cmf_mode")?.value || "no_CM",
    exportBsResults: checkedOf("export_bs_results", true),
    extraLoss:
      valueOf("body_loss_db", 1) +
      valueOf("slow_fading_margin_db", 4) +
      valueOf("foliage_loss_db", 4) +
      valueOf("interference_margin_db", 2) +
      valueOf("rain_margin_db", 0),
    bsHeight: valueOf("bs_height_m", 10),
    ueHeight: valueOf("ue_height_m", 1.6),
    mimoLayers: valueOf("ue_mimo_layers", 2),
    dirProb: valueOf("direction_change_prob_pct", 0.06) / 100,
    ricPeriod: valueOf("ric_control_period", 10),
    mroWindow: valueOf("mro_window", 240),
    pingpongPeriod: valueOf("pingpong_period", 10),
    scenarioPreset: $("scenario_preset")?.value || "default",
    stepsPerFrame: 3,
  };
}
/*
 * Inicializa um cenário completo.
 * Cria BSs, distribui UEs, atribui perfis de tráfego e zera métricas.
 * Se o kernel já existe, faz upload imediato dos buffers iniciais.
 */
function initSim() {
  const p = params();
  rngSeed = 42;
  const bs = makeBs(p.nBs, p.isd);
  const ueArr = new Float32Array(p.nUsers * 4);
  const profiles = [];
  const pedProb = valueOf("pedestrian_prob_pct", 80) / 100;
  const pedSpeed = valueOf("pedestrian_speed", 5);
  const vehicleSpeed = valueOf("vehicle_speed", 25);
  const lowWeight = valueOf("low_profile_prob_pct", 60);
  const medWeight = valueOf("medium_profile_prob_pct", 30);
  const highWeight = valueOf("high_profile_prob_pct", 10);
  const profileTotal = lowWeight + medWeight + highWeight || 100;
  const lowProb = lowWeight / profileTotal;
  const medProb = medWeight / profileTotal;
  for (let i = 0; i < p.nUsers; i++) {
    const [x, y] = randomPoint();
    const ped = rand() < pedProb;
    ueArr[i * 4] = x;
    ueArr[i * 4 + 1] = y;
    ueArr[i * 4 + 2] = ped ? pedSpeed : vehicleSpeed;
    ueArr[i * 4 + 3] = rand() * TAU;
    const r = rand();
    profiles[i] = r < lowProb ? 0 : r < lowProb + medProb ? 1 : 2;
  }
  const users = profiles.map((profile, i) => ({
    profile,
    bitrate:
      (profile == 0
        ? valueOf("low_bitrate_kbps", 96)
        : profile == 1
          ? valueOf("medium_bitrate_kbps", 5000)
          : valueOf("high_bitrate_kbps", 24000)) * 1e3,
    color: profile == 0 ? "#16a34a" : profile == 1 ? "#facc15" : "#dc2626",
    connected: false,
    bs: -1,
    prbs: 0,
    next: normal(
      valueOf("connection_attempt_mean", 20),
      valueOf("connection_attempt_std", 3),
      1,
    ),
    end: 0,
    cand: -1,
    tttTimer: 0,
    lastHo: -9999,
    lastBefore: -1,
  }));
  sim = {
    p,
    bs,
    users,
    ueArr,
    time: 0,
    ho: 0,
    pp: 0,
    rlf: 0,
    blocked: 0,
    bsHistory: [],
    hoEvents: [],
  };
  if (kernel) kernel.upload(ueArr, bsArray());
  draw();
  updateMetrics();
}
/* Serializa BSs no layout esperado pelo shader: x, y, tx efetivo e CIO. */
function bsArray() {
  const a = new Float32Array(sim.bs.length * 4);
  sim.bs.forEach((b, i) => {
    a[i * 4] = b.x;
    a[i * 4 + 1] = b.y;
    a[i * 4 + 2] = sim.p.txPower;
    a[i * 4 + 3] = b.cio;
  });
  return a;
}
function uploadBs() {
  if (kernel && sim) kernel.uploadBs(bsArray());
}
/*
 * Movimento especial do preset "Forçar handover".
 * Alguns UEs oscilam controladamente entre duas BSs para provocar
 * handover e ping-pong de forma reproduzível para testes.
 */
function applyForcedHandoverMotion() {
  if (!sim || sim.p.scenarioPreset !== "force_handover" || sim.bs.length < 2)
    return;
  const a = sim.bs[0],
    b = sim.bs[1];
  const dx = b.x - a.x,
    dy = b.y - a.y;
  const dist = Math.max(Math.hypot(dx, dy), 1);
  const ux = dx / dist,
    uy = dy / dist,
    px = -uy,
    py = ux;
  const mx = (a.x + b.x) / 2,
    my = (a.y + b.y) / 2;
  const tracked = Math.min(sim.p.nUsers, 80);
  const amp = Math.max(80, sim.p.isd * 0.42);
  const spread = Math.max(12, sim.p.isd * 0.02);
  const omega = TAU / 6;
  for (let i = 0; i < tracked; i++) {
    const phase = ((i % 4) * TAU) / 4;
    const lane = (i % 9) - 4;
    const swing = Math.sin(sim.time * omega + phase) * amp;
    sim.ueArr[i * 4] = mx + ux * swing + px * lane * spread;
    sim.ueArr[i * 4 + 1] = my + uy * swing + py * lane * spread;
    sim.ueArr[i * 4 + 2] = 0;
    sim.ueArr[i * 4 + 3] = 0;
  }
  if (kernel) kernel.upload(sim.ueArr, bsArray());
}
/* Recalcula na CPU o RSRP de um UE para uma BS específica. */
function rsrpFor(i, bsIndex) {
  const b = sim.bs[bsIndex];
  if (!b) return -1e9;
  const x = sim.ueArr[i * 4],
    y = sim.ueArr[i * 4 + 1];
  const dx = b.x - x,
    dy = b.y - y;
  const d2 = Math.hypot(dx, dy);
  const dh = sim.p.bsHeight - sim.p.ueHeight;
  const d3 = Math.max(Math.hypot(d2, dh), 10);
  const pl =
    13.54 +
    39.08 * Math.log10(d3) +
    20 * Math.log10(sim.p.freqGhz) -
    0.6 * (sim.p.ueHeight - 1.5);
  return sim.p.txPower - pl - sim.p.extraLoss;
}
/* Tenta estabelecer uma conexão inicial para o UE na melhor BS disponível. */
function establish(u, i, out) {
  const best = out[i * 4] | 0,
    rsrp = out[i * 4 + 3],
    sinr = out[i * 4 + 2];
  if (rsrp < sim.p.rxSens) {
    sim.blocked++;
    u.next =
      sim.time +
      normal(
        valueOf("connection_attempt_mean", 20),
        valueOf("connection_attempt_std", 3),
        1,
      );
    return;
  }
  const need = prbs(u.bitrate, sinr, sim.p);
  if (sim.bs[best].used + need <= TOTAL_PRBS) {
    sim.bs[best].used += need;
    u.connected = true;
    u.bs = best;
    u.prbs = need;
    u.end =
      sim.time +
      normal(
        valueOf("connection_duration_mean", 60),
        valueOf("connection_duration_std", 15),
        1,
      );
  } else {
    sim.blocked++;
    u.next =
      sim.time +
      normal(
        valueOf("connection_attempt_mean", 20),
        valueOf("connection_attempt_std", 3),
        1,
      );
  }
}
/* Libera recursos de rádio alocados pelo UE e limpa seu estado conectado. */
function release(u) {
  if (u.connected && u.bs >= 0) {
    sim.bs[u.bs].used = Math.max(0, sim.bs[u.bs].used - u.prbs);
  }
  u.connected = false;
  u.bs = -1;
  u.prbs = 0;
  u.cand = -1;
  u.tttTimer = 0;
}
/*
 * Executa handover efetivo.
 * A contagem de ping-pong segue o padrão A -> B -> A dentro da janela
 * `pingpongPeriod`. `hoEvents` mantém trilha auditável por UE.
 */
function handover(u, target, i, out) {
  const src = u.bs,
    need = prbs(u.bitrate, out[i * 4 + 2], sim.p);
  if (sim.bs[target].used + need > TOTAL_PRBS) return;
  const pingpong =
    sim.time - u.lastHo <= sim.p.pingpongPeriod && target === u.lastBefore;
  sim.bs[src].used = Math.max(0, sim.bs[src].used - u.prbs);
  sim.bs[target].used += need;
  sim.bs[src].ho.push(sim.time);
  sim.ho++;
  if (pingpong) {
    sim.pp++;
    sim.bs[src].pp.push(sim.time);
  }
  sim.hoEvents.push({
    time: sim.time,
    user: i,
    from: src,
    to: target,
    pingpong,
  });
  u.lastBefore = src;
  u.lastHo = sim.time;
  u.bs = target;
  u.prbs = need;
}
/* Ciclo near-RT RIC: aplica MRO/MLB sobre cada BS e reenvia CIO para GPU. */
function ric() {
  const min = sim.time - sim.p.mroWindow;
  for (const b of sim.bs) {
    b.ho = b.ho.filter((t) => t >= min);
    b.pp = b.pp.filter((t) => t >= min);
    b.rlf = b.rlf.filter((t) => t >= min);
    const total = b.ho.length,
      ppr = total ? b.pp.length / total : 0,
      rlfr = total ? b.rlf.length / total : 0;
    if (
      sim.p.cmf === "no_CM" ||
      sim.p.cmf === "prio_MRO" ||
      (sim.p.cmf === "prio_MLB" && load(b) <= 0.8182)
    ) {
      b.ttt = chooseTtt(ppr);
      b.hyst = chooseHyst(rlfr);
    }
    if (
      sim.p.cmf === "no_CM" ||
      sim.p.cmf === "prio_MLB" ||
      (sim.p.cmf === "prio_MRO" && !(ppr > 0.2667 || rlfr > 0.15))
    ) {
      b.cio = chooseCio(load(b));
    }
  }
  uploadBs();
}
/*
 * Um passo lógico da simulação.
 * Ordem principal:
 * 1. aplica movimento especial, quando necessário;
 * 2. executa GPU para atualizar movimento/RSRP/SINR;
 * 3. processa conexões, encerramentos, A3, handover e RLF;
 * 4. roda RIC periodicamente;
 * 5. registra CSV e atualiza canvas/métricas.
 */
async function simStep() {
  applyForcedHandoverMotion();
  const out = await kernel.step({
    ...sim.p,
    time: sim.time,
    seed: Math.floor(sim.time * 1000) + 42,
  });
  sim.time += sim.p.dt;
  for (let i = 0; i < sim.users.length; i++) {
    const u = sim.users[i];
    if (!u.connected) {
      if (sim.time >= u.next) establish(u, i, out);
      continue;
    }
    if (sim.time >= u.end) {
      release(u);
      u.next =
        sim.time +
        normal(
          valueOf("connection_attempt_mean", 20),
          valueOf("connection_attempt_std", 3),
          1,
        );
      continue;
    }
    const sinr = out[i * 4 + 2],
      best = out[i * 4] | 0;
    let servingRsrp = rsrpFor(i, u.bs);
    if (best !== u.bs) {
      const target = out[i * 4 + 1];
      const current = servingRsrp + sim.bs[u.bs].cio;
      if (target > current + sim.bs[u.bs].hyst) {
        if (u.cand === best) u.tttTimer += sim.p.dt;
        else {
          u.cand = best;
          u.tttTimer = sim.p.dt;
        }
        if (u.tttTimer >= sim.bs[u.bs].ttt) {
          handover(u, best, i, out);
          u.cand = -1;
          u.tttTimer = 0;
          continue;
        }
      } else {
        u.cand = -1;
        u.tttTimer = 0;
      }
    }
    const rlfSinrLimit = sim.p.scenarioPreset === "force_handover" ? -30 : -6;
    if (servingRsrp < sim.p.rxSens || sinr < rlfSinrLimit) {
      sim.bs[u.bs].rlf.push(sim.time);
      sim.rlf++;
      release(u);
      u.next =
        sim.time +
        normal(
          valueOf("connection_attempt_mean", 20),
          valueOf("connection_attempt_std", 3),
          1,
        );
      continue;
    }
  }
  if (
    Math.floor((sim.time - sim.p.dt) / sim.p.ricPeriod) !==
    Math.floor(sim.time / sim.p.ricPeriod)
  )
    ric();
  if (sim.p.exportBsResults) {
    const prevSec = Math.floor(sim.time - sim.p.dt + 1e-9),
      curSec = Math.floor(sim.time + 1e-9);
    for (let sec = prevSec + 1; sec <= curSec; sec++) recordBs(sec);
  }
  if (Math.floor(sim.time * 10) % 5 === 0) {
    sim.ueArr = await kernel.readUe(sim.p.nUsers);
    draw();
    updateMetrics();
  }
}
/* Armazena snapshot por BS para posterior exportação CSV. */
function recordBs(time = sim.time) {
  for (const b of sim.bs)
    sim.bsHistory.push({
      time,
      bs: b.id + 1,
      availability: Math.max(0, 1 - load(b)),
      cio: b.cio,
      hyst: b.hyst,
      ttt: b.ttt,
    });
}
/* Loop de animação: agrupa vários passos lógicos por frame visual. */
async function loop() {
  if (!running || paused) return;
  try {
    for (let k = 0; k < sim.p.stepsPerFrame && sim.time < sim.p.simTime; k++)
      await simStep();
    draw();
    updateMetrics();
    if (sim.time >= sim.p.simTime) {
      running = false;
      setRunningButtons(false);
      setText("status-message", "Simulação concluída.");
      updateCsvButton();
      return;
    }
    raf = requestAnimationFrame(loop);
  } catch (e) {
    running = false;
    paused = false;
    setRunningButtons(false);
    setText("status-message", `Erro na simulação: ${e.message}`);
    console.error(e);
  }
}
/* Atualiza os cartões de métricas e botões dependentes do estado atual. */
function updateMetrics() {
  if (!sim) return;
  const c = sim.users.filter((u) => u.connected).length;
  const loads = sim.bs.map(load);
  const progress =
    Math.min(100, (sim.time / sim.p.simTime) * 100).toFixed(1) + "%";
  setText("progress", progress);
  setText("connected-count", c);
  setText(
    "user-satisfaction",
    ((c / (c + sim.blocked || 1)) * 100).toFixed(1) + "%",
  );
  setText("handovers", sim.ho);
  setText("pingpongs", sim.pp);
  setText("rlfs", sim.rlf);
  setText("call-blockages", sim.blocked);
  setText(
    "avg-load",
    ((loads.reduce((a, b) => a + b, 0) / loads.length) * 100).toFixed(1) + "%",
  );
  setText("max-load", (Math.max(...loads) * 100).toFixed(1) + "%");
  setText("antenna-count", sim.bs.length);
  setText("last-update", new Date().toLocaleTimeString());
  setText(
    "scenario-summary",
    `${sim.p.nBs} antenas / ${sim.p.nUsers} UEs / ${sim.p.simTime}s`,
  );
  setText(
    "scenario-preset-summary",
    $("scenario_preset")?.selectedOptions?.[0]?.textContent || "Padrão",
  );
  updateCsvButton();
}
/* Conversões entre coordenadas reais em metros e coordenadas do canvas. */
function sx(x) {
  return ((x + 2200) / 6400) * canvasEl().width;
}
function sy(y) {
  return canvasEl().height - ((y + 2200) / 6600) * canvasEl().height;
}
/* Converte raio em metros para pixels, preservando proporção visual. */
function metersToCanvasRadius(meters) {
  const cv = canvasEl();
  if (!cv) return 0;
  const scaleX = cv.width / 6400;
  const scaleY = cv.height / 6600;
  return meters * Math.min(scaleX, scaleY);
}
/*
 * Estima raio de cobertura por RSRP.
 * Resolve a fórmula de pathloss para a distância máxima em que:
 * RSRP >= sensibilidade RX configurada.
 */
function coverageRadiusMeters() {
  if (!sim) return 0;
  const maxPathLoss = sim.p.txPower - sim.p.extraLoss - sim.p.rxSens;
  const offset =
    13.54 + 20 * Math.log10(sim.p.freqGhz) - 0.6 * (sim.p.ueHeight - 1.5);
  const d3 = Math.pow(10, (maxPathLoss - offset) / 39.08);
  const dh = sim.p.bsHeight - sim.p.ueHeight;
  const d2 = Math.sqrt(Math.max(d3 * d3 - dh * dh, 0));
  return Number.isFinite(d2) ? Math.max(0, d2) : 0;
}
/* Desenha o círculo tracejado de cobertura RX de cada antena. */
function drawCoverageCircle(ctx, x, y, radiusPx) {
  ctx.save();
  ctx.strokeStyle = "rgba(37,99,235,.32)";
  ctx.fillStyle = "rgba(37,99,235,.055)";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([7, 5]);
  ctx.beginPath();
  ctx.arc(x, y, radiusPx, 0, TAU);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}
/* Desenha o marcador visual de antena celular no canvas. */
function drawCellAntenna(ctx, x, y) {
  ctx.save();
  ctx.translate(x, y);
  ctx.strokeStyle = "#1d3557";
  ctx.fillStyle = "#1d3557";
  ctx.lineWidth = 1.6;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(0, -13);
  ctx.lineTo(-7, 11);
  ctx.lineTo(7, 11);
  ctx.closePath();
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-4.5, 4);
  ctx.lineTo(4.5, 4);
  ctx.moveTo(-2.5, -4);
  ctx.lineTo(2.5, -4);
  ctx.moveTo(-5.5, 9);
  ctx.lineTo(2.5, -4);
  ctx.moveTo(5.5, 9);
  ctx.lineTo(-2.5, -4);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(0, -13, 2.2, 0, TAU);
  ctx.fill();
  ctx.fillStyle = "#457b9d";
  ctx.fillRect(-11, -9, 4, 11);
  ctx.fillRect(7, -9, 4, 11);
  ctx.strokeStyle = "#457b9d";
  ctx.beginPath();
  ctx.arc(0, -13, 9, -0.7, 0.7);
  ctx.arc(0, -13, 9, Math.PI - 0.7, Math.PI + 0.7);
  ctx.arc(0, -13, 14, -0.55, 0.55);
  ctx.arc(0, -13, 14, Math.PI - 0.55, Math.PI + 0.55);
  ctx.stroke();
  ctx.restore();
}
/*
 * Renderização principal.
 * Desenha fundo, grade, polígono da área, cobertura RX, carga das BSs,
 * antenas, UEs e texto de tempo simulado.
 */
function draw() {
  const cv = canvasEl();
  if (!cv) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (let x = 0; x < cv.width; x += 60) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, cv.height);
    ctx.stroke();
  }
  for (let y = 0; y < cv.height; y += 60) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(cv.width, y);
    ctx.stroke();
  }
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  POLY.forEach(([x, y], i) =>
    i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y)),
  );
  ctx.closePath();
  ctx.stroke();
  if (!sim) return;
  const coveragePx = metersToCanvasRadius(coverageRadiusMeters());
  for (const b of sim.bs) {
    const x = sx(b.x),
      y = sy(b.y);
    drawCoverageCircle(ctx, x, y, coveragePx);
    const r = 18 + load(b) * 24;
    ctx.fillStyle = "rgba(69,123,157,.10)";
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
    ctx.fill();
    drawCellAntenna(ctx, x, y);
    ctx.fillStyle = "#334155";
    ctx.font = "11px Arial";
    ctx.fillText(String(b.id + 1), sx(b.x) + 7, sy(b.y) - 7);
  }
  for (let i = 0; i < sim.users.length; i++) {
    const u = sim.users[i],
      x = sim.ueArr[i * 4],
      y = sim.ueArr[i * 4 + 1];
    ctx.fillStyle = u.connected ? "#2563eb" : u.color;
    ctx.globalAlpha = u.connected ? 0.9 : 0.55;
    ctx.beginPath();
    ctx.arc(sx(x), sy(y), u.connected ? 3.3 : 2.2, 0, TAU);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#334155";
  ctx.font = "13px Arial";
  ctx.fillText(`Tempo = ${sim.time.toFixed(1)} s`, 16, 22);
}
/* Sincroniza texto/estilo dos botões que iniciam ou param a simulação. */
function setRunningButtons(isRunning) {
  for (const id of ["setup-start-button", "start-button"]) {
    const btn = $(id);
    if (btn) {
      btn.textContent = isRunning ? "Parar Simulação" : "Iniciar Simulação";
      btn.classList.toggle("stop-mode", isRunning);
    }
  }
}
/* Alterna entre as abas Setup e Visualização. */
function switchTab(name) {
  const setup = name === "setup";
  $("setup-panel")?.classList.toggle("active", setup);
  $("visual-panel")?.classList.toggle("active", !setup);
  $("tab-setup")?.classList.toggle("active", setup);
  $("tab-visual")?.classList.toggle("active", !setup);
}
/*
 * Aplica presets de cenário.
 * Cada preset redefine todos os campos principais para evitar herança
 * acidental de valores de um preset selecionado anteriormente.
 */
function applyPreset() {
  const v = $("scenario_preset")?.value || "default";
  const presets = {
    default: {
      nBs: 19,
      nUsers: 380,
      isd: 600,
      cmf: "no_CM",
      ttt: 0.064,
      rxSens: -80,
      hyst: 0,
      cio: 0,
      interference: 2,
    },
    force_handover: {
      nBs: 2,
      nUsers: 40,
      isd: 420,
      cmf: "no_CM",
      ttt: 0.016,
      rxSens: -130,
      hyst: 0,
      cio: 0,
      interference: 0,
    },
    high_density: {
      nBs: 19,
      nUsers: 900,
      isd: 500,
      cmf: "prio_MLB",
      ttt: 0.064,
      rxSens: -80,
      hyst: 0,
      cio: 0,
      interference: 2,
    },
    low_interference: {
      nBs: 19,
      nUsers: 220,
      isd: 850,
      cmf: "no_CM",
      ttt: 0.064,
      rxSens: -80,
      hyst: 0,
      cio: 0,
      interference: 0,
    },
  };
  const preset = presets[v] || presets.default;
  $("n_bs").value = preset.nBs;
  $("n_users").value = preset.nUsers;
  $("users_per_bs").value = Math.max(1, Math.round(preset.nUsers / preset.nBs));
  $("inter_site_distance").value = preset.isd;
  $("cmf_mode").value = preset.cmf;
  $("default_ttt_s").value = preset.ttt;
  $("ue_rx_sensitivity_dbm").value = preset.rxSens;
  $("default_hysteresis_db").value = preset.hyst;
  $("default_cio_db").value = preset.cio;
  $("interference_margin_db").value = preset.interference;
  $("sim_time").value = 1000;
  $("connection_attempt_mean").value = 20;
  $("connection_attempt_std").value = 3;
  $("connection_duration_mean").value = 60;
  $("connection_duration_std").value = 15;
  $("low_bitrate_kbps").value = 96;
  $("medium_bitrate_kbps").value = 5000;
  $("high_bitrate_kbps").value = 24000;
  $("low_profile_prob_pct").value = 60;
  $("medium_profile_prob_pct").value = 30;
  $("high_profile_prob_pct").value = 10;
  $("pingpong_period").value = 10;
  $("ric_control_period").value = 10;
  if (v === "force_handover") {
    $("sim_time").value = 60;
    $("connection_attempt_mean").value = 0.1;
    $("connection_attempt_std").value = 0;
    $("connection_duration_mean").value = 60;
    $("connection_duration_std").value = 0;
    $("low_bitrate_kbps").value = 96;
    $("low_profile_prob_pct").value = 100;
    $("medium_profile_prob_pct").value = 0;
    $("high_profile_prob_pct").value = 0;
    $("pingpong_period").value = 10;
    $("ric_control_period").value = 10;
  }
  initSim();
}
/* Inicializa/paralisa a execução conforme o estado atual do simulador. */
async function startSimulation() {
  try {
    if (running) {
      running = false;
      paused = false;
      cancelAnimationFrame(raf);
      setRunningButtons(false);
      setText("status-message", "Simulação parada.");
      return;
    }
    const p = params();
    await ensureKernelCapacity(p);
    initSim();
    running = true;
    paused = false;
    setRunningButtons(true);
    setText("status-message", "Simulação iniciada.");
    switchTab("visual");
    loop();
  } catch (e) {
    setText("status-message", e.message);
    alert(e.message);
  }
}
/* Exporta histórico de BSs como CSV baixável no navegador. */
function downloadCsv() {
  if (!sim?.bsHistory?.length) return;
  let csv =
    "time,current bs,availability,cio,hyst,ttt\n" +
    sim.bsHistory
      .map(
        (r) =>
          `${r.time.toFixed(1)},${r.bs},${r.availability.toFixed(4)},${r.cio.toFixed(4)},${r.hyst.toFixed(4)},${r.ttt.toFixed(4)}`,
      )
      .join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([csv], {
      type: "text/csv",
    }),
  );
  a.download = "bs_history_webgpu.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}
/* Habilita o botão de CSV apenas quando há histórico disponível. */
function updateCsvButton() {
  const btn = $("download-csv-button");
  if (btn) btn.disabled = !sim?.bsHistory?.length;
}
/* Mantém consistência entre total de UEs e usuários por BS. */
function syncUserFields(sourceId) {
  const nBs = Math.max(1, Math.trunc(valueOf("n_bs", 19)));
  if (sourceId === "users_per_bs" || sourceId === "n_bs") {
    const usersPerBs = Math.max(1, Math.trunc(valueOf("users_per_bs", 20)));
    if ($("n_users")) $("n_users").value = String(nBs * usersPerBs);
    return;
  }
  if (sourceId === "n_users") {
    const nUsers = Math.max(1, Math.trunc(valueOf("n_users", 380)));
    if ($("users_per_bs"))
      $("users_per_bs").value = String(Math.max(1, Math.round(nUsers / nBs)));
  }
}
/* Registra eventos de UI, valida WebGPU e cria o cenário inicial. */
function initUi() {
  $("tab-setup")?.addEventListener("click", () => switchTab("setup"));
  $("tab-visual")?.addEventListener("click", () => switchTab("visual"));
  $("setup-visual-shortcut")?.addEventListener("click", () =>
    switchTab("visual"),
  );
  $("setup-start-button")?.addEventListener("click", startSimulation);
  $("start-button")?.addEventListener("click", startSimulation);
  $("download-csv-button")?.addEventListener("click", downloadCsv);
  $("scenario_preset")?.addEventListener("change", applyPreset);
  $("language-toggle")?.addEventListener("click", () =>
    alert(
      "A troca de idioma da interface original não é necessária para a simulação WebGPU local.",
    ),
  );
  document
    .querySelectorAll("#setup-panel input, #setup-panel select")
    .forEach((el) => {
      if (el.id !== "scenario_preset")
        el.addEventListener("change", () => {
          syncUserFields(el.id);
          initSim();
        });
    });
  try {
    if (!navigator.gpu) throw Error("WebGPU indisponível neste navegador.");
    setText("status-message", "WebGPU disponível. Aguardando início.");
  } catch (e) {
    setText("status-message", e.message);
  }
  switchTab("setup");
  initSim();
}
document.addEventListener("DOMContentLoaded", initUi);
