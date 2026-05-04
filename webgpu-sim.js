/*
 * Módulo WebGPU standalone para simulação RAN.
 * ------------------------------------------------------------
 * Este arquivo exporta `WebGpuRanKernel`, uma classe reutilizável para:
 * - inicializar dispositivo WebGPU;
 * - alocar buffers para UEs, BSs, parâmetros e resultados;
 * - executar um compute shader WGSL por passo de simulação;
 * - retornar para a CPU a melhor BS, RSRP e SINR de cada UE.
 *
 * Observação: a aplicação principal atualmente mantém uma versão inline
 * equivalente no `app.js`, mas este módulo documentado preserva uma API
 * limpa caso o projeto volte a importar o kernel separadamente.
 */

/*
 * Shader WGSL.
 * Cada thread processa um UE independente, o que torna o cálculo adequado
 * para paralelismo massivo em GPU. O shader:
 * 1. atualiza direção/posição do UE;
 * 2. calcula pathloss e potência recebida de cada BS;
 * 3. escolhe a BS com maior RSRP ajustado por CIO;
 * 4. calcula SINR usando a potência das demais BSs como interferência.
 */
const KERNEL = /* wgsl */ `
struct Params {
  // Quantidades e relógio lógico da simulação.
  nUsers:u32, nBs:u32, dt:f32, time:f32,
  // Parâmetros de enlace e propagação.
  txPower:f32, freqGhz:f32, bodyLoss:f32, extraLoss:f32,
  ueHeight:f32, bsHeight:f32, thermalNoise:f32, bandwidth:f32,
  // Figura de ruído, semente pseudoaleatória e padding de alinhamento.
  noiseFigure:f32, seed:u32, _pad0:u32, _pad1:u32,
};

@group(0) @binding(0) var<storage, read_write> ue: array<vec4<f32>>;       // x,y,speed,dir
@group(0) @binding(1) var<storage, read> bs: array<vec4<f32>>;              // x,y,tx,cio
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;       // best,rsrp,sinr,rand
@group(0) @binding(3) var<uniform> p: Params;

fn rand01(a:u32, b:u32) -> f32 {
  // Hash determinístico barato para pseudoaleatoriedade dentro do shader.
  var x:u32 = a * 747796405u + b * 2891336453u + p.seed * 277803737u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) / 4294967295.0;
}

fn log10v(v:f32) -> f32 { return log(v) / log(10.0); }
fn dbmToMw(dbm:f32) -> f32 { return pow(10.0, dbm / 10.0); }
fn mwToDbm(mw:f32) -> f32 { return 10.0 * log10v(max(mw, 1e-30)); }

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.nUsers) { return; }

  // Atualiza direção e posição do UE no próprio buffer de entrada.
  var u = ue[i];
  let turn = rand01(i, u32(p.time * 1000.0));
  if (turn < 0.0006) { u.w = rand01(i + 17u, u32(p.time * 333.0)) * 6.2831853; }

  var nx = u.x + u.z * cos(u.w) * p.dt;
  var ny = u.y + u.z * sin(u.w) * p.dt;
  if (nx < -2100.0 || nx > 3900.0 || ny < -2100.0 || ny > 4100.0) {
    u.w = rand01(i + 31u, u32(p.time * 777.0)) * 6.2831853;
  } else {
    u.x = nx; u.y = ny;
  }
  ue[i] = u;

  var bestIdx:u32 = 0u;
  var bestRsrp:f32 = -1e9;
  var allMw:f32 = 0.0;
  var rxDbm: array<f32, 64>;

  // Varre todas as BSs para calcular RSRP e selecionar a melhor servidora.
  for (var j:u32 = 0u; j < p.nBs; j = j + 1u) {
    let b = bs[j];
    let dx = b.x - u.x;
    let dy = b.y - u.y;
    let d2 = sqrt(dx*dx + dy*dy);
    let d3 = max(sqrt(d2*d2 + (p.bsHeight - p.ueHeight)*(p.bsHeight - p.ueHeight)), 10.0);
    let pl = 13.54 + 39.08 * log10v(d3) + 20.0 * log10v(p.freqGhz) - 0.6 * (p.ueHeight - 1.5);
    let rx = b.z - pl - p.extraLoss;
    rxDbm[j] = rx;
    allMw = allMw + dbmToMw(rx);
    let score = rx + b.w;
    if (score > bestRsrp) { bestRsrp = score; bestIdx = j; }
  }

  let signal = dbmToMw(rxDbm[bestIdx]);
  let noise = dbmToMw(p.thermalNoise + 10.0 * log10v(p.bandwidth) + p.noiseFigure);
  let sinr = 10.0 * log10v(signal / max(allMw - signal + noise, 1e-30));
  // Saída por UE: índice da melhor BS, RSRP ajustado, SINR e random auxiliar.
  out[i] = vec4<f32>(f32(bestIdx), bestRsrp, sinr, rand01(i + 99u, u32(p.time * 1000.0)));
}
`;

/*
 * Classe de alto nível que esconde a verbosidade da API WebGPU.
 * O chamador fornece arrays Float32Array e recebe arrays Float32Array
 * sem lidar diretamente com command encoders, bind groups ou buffers.
 */
export class WebGpuRanKernel {
  constructor() {
    this.ready = false;
  }

  /*
   * Inicializa WebGPU e aloca buffers dimensionados pelo pior caso esperado.
   * Cada UE ou BS ocupa um vec4<f32>, ou seja, 16 bytes.
   */
  async init(maxUsers, maxBs) {
    if (!navigator.gpu) throw new Error("WebGPU indisponível neste navegador.");
    this.adapter = await navigator.gpu.requestAdapter();
    if (!this.adapter) throw new Error("Adaptador WebGPU não encontrado.");
    this.device = await this.adapter.requestDevice();
    this.maxUsers = maxUsers;
    this.maxBs = maxBs;

    this.ueBuffer = this.device.createBuffer({
      size: maxUsers * 16,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    this.bsBuffer = this.device.createBuffer({
      size: maxBs * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.outBuffer = this.device.createBuffer({
      size: maxUsers * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.paramsBuffer = this.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.readBuffer = this.device.createBuffer({
      size: maxUsers * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const module = this.device.createShaderModule({ code: KERNEL });
    this.pipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.ueBuffer } },
        { binding: 1, resource: { buffer: this.bsBuffer } },
        { binding: 2, resource: { buffer: this.outBuffer } },
        { binding: 3, resource: { buffer: this.paramsBuffer } },
      ],
    });
    this.ready = true;
    return this.adapter.info || {};
  }

  /* Envia para a GPU o estado inicial/atual dos UEs e das BSs. */
  upload(ueArray, bsArray) {
    this.device.queue.writeBuffer(this.ueBuffer, 0, ueArray);
    this.device.queue.writeBuffer(this.bsBuffer, 0, bsArray);
  }

  /*
   * Executa um passo do kernel.
   * O objeto `params` é empacotado manualmente em um buffer de 64 bytes,
   * respeitando o layout declarado em WGSL.
   */
  async step(params) {
    const u32 = new Uint32Array(16);
    const f32 = new Float32Array(u32.buffer);
    u32[0] = params.nUsers;
    u32[1] = params.nBs;
    f32[2] = params.dt;
    f32[3] = params.time;
    f32[4] = params.txPower;
    f32[5] = params.freqGhz;
    f32[6] = params.bodyLoss;
    f32[7] = params.extraLoss;
    f32[8] = params.ueHeight;
    f32[9] = params.bsHeight;
    f32[10] = -174.0;
    f32[11] = params.bandwidth;
    f32[12] = params.noiseFigure;
    u32[13] = params.seed;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, u32.buffer);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(params.nUsers / 128));
    pass.end();
    encoder.copyBufferToBuffer(
      this.outBuffer,
      0,
      this.readBuffer,
      0,
      params.nUsers * 16,
    );
    this.device.queue.submit([encoder.finish()]);
    await this.readBuffer.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.readBuffer.getMappedRange()).slice(
      0,
      params.nUsers * 4,
    );
    this.readBuffer.unmap();
    return out;
  }

  /* Lê de volta as posições atuais dos UEs para renderização no canvas. */
  async readUe(nUsers) {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(
      this.ueBuffer,
      0,
      this.readBuffer,
      0,
      nUsers * 16,
    );
    this.device.queue.submit([encoder.finish()]);
    await this.readBuffer.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(this.readBuffer.getMappedRange()).slice(
      0,
      nUsers * 4,
    );
    this.readBuffer.unmap();
    return data;
  }
}
