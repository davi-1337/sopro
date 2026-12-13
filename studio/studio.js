"use strict";

const el = (id) => document.getElementById(id);
const form = el("studio");
const script = el("script");
const speed = el("speed");
const render = el("render");
const audio = el("audio");
const play = el("play");
const seek = el("seek");
const download = el("download");
const canvas = el("wave");

function drawRibbon() {
  const ns = "http://www.w3.org/2000/svg";
  for (const [layer, color] of ["#392f85", "#ff5532"].entries()) {
    const group = document.createElementNS(ns, "g");
    group.setAttribute("stroke", color);
    group.setAttribute("fill", "none");
    group.setAttribute("stroke-width", "1.2");
    for (let i = 0; i < 21; i++) {
      const path = document.createElementNS(ns, "path");
      const phase = i / 20;
      let d = "";
      for (let x = 0; x <= 750; x += 2) {
        const u = x / 750;
        const envelope = Math.sin(Math.PI * u) ** 1.6;
        const wave = Math.sin(17 * u - phase * 2.7 + layer * 1.9 + 3.3);
        const shape = 0.54 + 0.46 * Math.sin(9 * u - phase * 3 + layer * 2.6 - 1);
        const y = 85 + 80 * wave * envelope * shape;
        d += (x ? "L" : "M") + x + " " + y.toFixed(2);
      }
      path.setAttribute("d", d);
      group.append(path);
    }
    el("ribbon").append(group);
  }
}

drawRibbon();

const examples = [
  script.value,
  "A gente se encontra na saída do metrô? Eu levo o violão e você escolhe o caminho. Se chover, a gente toca na varanda mesmo.",
  "Quando a luz do farol passou pela janela, o gato levantou a cabeça. Pela primeira vez naquela noite, havia alguém na praia.",
  "No episódio de hoje, vamos visitar uma biblioteca que abre as portas à meia-noite. O endereço? Uma plataforma de trem em São Paulo.",
  "Você já reparou que, em certas ruas de Belo Horizonte, dá pra saber a hora pelo cheiro do pão de queijo saindo do forno?",
];
let example = 0;
let busy = false;
let lastTake = null;
let audioUrl = null;
let peaks = null;
const modelNames = { sopro: "Sopro", expressivo: "Expressivo", conversa: "Conversa" };
const rate = ({ speed, mode }) => (mode === "sopro" ? "" : "≈ ") + speed.toFixed(2).replace(".", ",") + "×";
const time = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");

function current() {
  return {
    text: script.value.trim(),
    voice: form.elements.voice.value,
    speed: Number(speed.value),
    mode: form.elements.mode.value,
    emotion: form.elements.emotion.value,
  };
}

function refresh() {
  const settings = current();
  const compact = settings.mode === "sopro";
  el("rate").textContent = rate(settings);
  speed.labels[0].textContent = compact ? "Velocidade" : "Velocidade aproximada";
  speed.setAttribute("aria-valuetext", rate(settings));
  const limit = compact ? 1800 : 550;
  if (script.maxLength !== limit) script.maxLength = limit;
  const overflow = script.value.length - limit;
  el("overflow").textContent = overflow > 0
    ? "O modelo " + modelNames[settings.mode] + " aceita até 550 caracteres. Encurte o texto ou escolha o Sopro."
    : "";
  script.setAttribute("aria-invalid", String(overflow > 0));
  el("count").textContent = script.value.length + " / " + script.maxLength;
  el("count").classList.toggle("full", script.value.length >= script.maxLength);
  el("clear").disabled = !script.value;
  render.disabled = busy || !settings.text || overflow > 0;
  if (!busy) {
    const stale = lastTake && Object.keys(settings).some(key => settings[key] !== lastTake[key]);
    el("status").textContent = stale ? "O áudio disponível é da versão anterior. Gere de novo para ouvir as alterações." : "";
  }
}

function replaceText(text) {
  if (script.value && !examples.includes(script.value)
      && !window.confirm("Descartar o texto atual?")) return;
  script.value = text;
  script.scrollTop = 0;
  script.focus();
  refresh();
}

form.addEventListener("input", refresh);
el("clear").addEventListener("click", () => replaceText(""));
el("example").addEventListener("click", () => {
  example = (example + 1) % examples.length;
  replaceText(examples[example]);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    if (!render.disabled) form.requestSubmit();
  }
});
refresh();

async function loadModels() {
  let available = false;
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    available = response.ok && (await response.json()).expressivo === true;
  } catch {
    // The default voice model stays available if status cannot be read.
  }
  for (const radio of form.elements.mode) {
    if (radio.value !== "sopro") radio.disabled = !available;
  }
  form.elements.mode.value = available ? "expressivo" : "sopro";
  el("setup").hidden = available;
  refresh();
}
loadModels();

// Reduce one channel to peak amplitudes. Keep only a small envelope in memory.
async function envelope(blob) {
  const context = new OfflineAudioContext(1, 1, 24000);
  const decoded = await context.decodeAudioData(await blob.arrayBuffer());
  const samples = decoded.getChannelData(0);
  const values = new Float32Array(1000);
  const stride = samples.length / values.length;
  for (let i = 0; i < values.length; i++) {
    const end = Math.floor((i + 1) * stride);
    for (let j = Math.floor(i * stride); j < end; j++) {
      values[i] = Math.max(values[i], Math.abs(samples[j]));
    }
  }
  const max = Math.max(...values);
  if (!max) throw new Error("O áudio recebido está em silêncio. Tente gerar de novo.");
  return values.map(v => Math.sqrt(v / max));
}

function drawWave() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const bars = Math.max(1, Math.floor(width / 4));
  const progress = Number(seek.value) / Number(seek.max);
  for (let i = 0; i < bars; i++) {
    let value = 0;
    if (peaks) {
      const first = Math.floor(i * peaks.length / bars);
      const last = Math.ceil((i + 1) * peaks.length / bars);
      for (let j = first; j < last; j++) value = Math.max(value, peaks[j]);
    }
    const size = Math.max(3, value * height);
    ctx.fillStyle = peaks ? (i / bars < progress ? "#ff754f" : "#c4c1ea") : "#8784ae";
    ctx.fillRect((i + .5) * width / bars - 1, (height - size) / 2, 2, size);
  }
  if (peaks) {
    ctx.fillStyle = "#fffef9";
    ctx.fillRect(Math.min(width - 2, progress * width), 0, 2, height);
  }
}

new ResizeObserver(drawWave).observe(canvas);

function updatePlayer() {
  seek.value = audio.currentTime;
  el("now").textContent = time(audio.currentTime);
  seek.setAttribute("aria-valuetext", time(audio.currentTime) + " de " + time(Number(seek.max)));
  drawWave();
}
audio.addEventListener("loadedmetadata", () => {
  if (!Number.isFinite(audio.duration)) return;
  seek.max = audio.duration;
  el("length").textContent = time(audio.duration);
  play.disabled = seek.disabled = download.disabled = false;
  updatePlayer();
});
audio.addEventListener("timeupdate", updatePlayer);
audio.addEventListener("play", () => {
  play.classList.add("playing");
  play.setAttribute("aria-label", "Pausar");
});
audio.addEventListener("pause", () => {
  play.classList.remove("playing");
  play.setAttribute("aria-label", "Reproduzir");
});
audio.addEventListener("error", () => {
  el("error").textContent = "O navegador não conseguiu reproduzir esse áudio.";
  play.disabled = seek.disabled = true;
});
seek.addEventListener("input", () => {
  audio.currentTime = Number(seek.value);
  updatePlayer();
});
play.addEventListener("click", async () => {
  if (!audio.paused) return audio.pause();
  try {
    await audio.play();
  } catch (error) {
    if (error.name !== "AbortError") el("error").textContent = "Não foi possível reproduzir o áudio.";
  }
});
download.addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = "sopro-" + lastTake.voice + ".wav";
  link.href = audioUrl;
  link.click();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || render.disabled) return;
  const settings = current();
  busy = true;
  audio.pause();
  document.body.classList.add("busy");
  render.querySelector("span").textContent = "Gerando…";
  el("error").textContent = "";
  el("status").textContent = settings.mode !== "sopro"
    ? "O modelo " + modelNames[settings.mode] + " está gerando o áudio. A primeira geração pode levar alguns minutos."
    : "Preparando a narração. A primeira geração pode demorar um pouco.";
  const start = performance.now();
  el("elapsed").textContent = "0:00";
  const timer = setInterval(() => {
    el("elapsed").textContent = time((performance.now() - start) / 1000);
  }, 1000);
  refresh();
  let success = false;
  try {
    const response = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    });
    if (!response.ok || response.headers.get("Content-Type")?.includes("application/json")) {
      const message = await response.json().catch(() => null);
      throw new Error(message?.error || "O servidor não conseguiu gerar a voz. Tente novamente.");
    }
    const blob = await response.blob();
    const values = await envelope(blob);
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    lastTake = settings;
    peaks = values;
    audioUrl = URL.createObjectURL(blob);
    audio.pause();
    play.disabled = seek.disabled = download.disabled = true;
    audio.src = audioUrl;
    const speaker = settings.voice === "luma" ? "Luma" : "Bento";
    el("take").textContent = [speaker, modelNames[settings.mode], rate(settings)].join(" · ");
    success = true;
  } catch (error) {
    el("error").textContent = error instanceof TypeError
      ? "Não foi possível conectar ao estúdio. Confira se o servidor está rodando."
      : error.name === "EncodingError" ? "O áudio recebido é inválido." : error.message;
  } finally {
    clearInterval(timer);
    el("elapsed").textContent = "";
    busy = false;
    document.body.classList.remove("busy");
    render.querySelector("span").textContent = "Gerar voz";
    refresh();
    if (success && !el("status").textContent) el("status").textContent = "Narração pronta para ouvir.";
  }
});
