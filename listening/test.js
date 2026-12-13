"use strict";

const $ = (selector) => document.querySelector(selector);
const choices = [...document.querySelectorAll(".choices button")];
const key = "sopro.escuta.v1";
let catalog, session, tracks = [];

function fresh() {
  const trials = catalog.map((row) => ({
    ...row,
    presentation: Math.random() < 0.5 ? { A: "a", B: "b" } : { A: "b", B: "a" },
  }));
  for (let i = trials.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [trials[i], trials[j]] = [trials[j], trials[i]];
  }
  return { version: 1, trials };
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (saved?.version !== 1 || saved.trials.length !== catalog.length) return fresh();
    const remaining = new Map(catalog.map((row) => [row.id, row]));
    for (const trial of saved.trials) {
      const row = remaining.get(trial.id);
      if (!row || Object.keys(row).some((field) => row[field] !== trial[field])) return fresh();
      remaining.delete(row.id);
      const { A, B } = trial.presentation;
      if (!["ab", "ba"].includes(A + B)) return fresh();
      if (![undefined, "A", "B", "tie"].includes(trial.vote)) return fresh();
    }
    return saved;
  } catch {
    return fresh();
  }
}

function persist() {
  try {
    localStorage.setItem(key, JSON.stringify(session));
  } catch {
    $("#storage").textContent = "Mantenha a página aberta até baixar as respostas.";
  }
}

function update() {
  if (!tracks.length) return;
  const ready = tracks.every((track) => track.heard);
  choices.forEach((button) => { button.disabled = !ready; });
  $("#help").textContent = ready
    ? "Escolha para avançar. Você também pode ouvir de novo."
    : "Ouça as duas leituras até o fim para votar.";
}

function player(trial, side) {
  const button = $("#player").content.firstElementChild.cloneNode(true);
  const track = { audio: new Audio(), heard: false };
  const { audio } = track;
  const title = "Leitura " + side;
  button.querySelector("b").textContent = title;
  // Both sides have the same progress decoration to avoid previewing the audio.
  const bars = Array.from({ length: 36 }, (_, i) => {
    const bar = document.createElement("i");
    bar.style.height = (4 + Math.round(12 * Math.abs(Math.sin(i * .7) * Math.cos(i * .14)))) + "px";
    button.querySelector(".bars").append(bar);
    return bar;
  });
  function paint() {
    const playing = !audio.paused && !audio.ended;
    button.classList.toggle("playing", playing);
    const action = playing ? "Pausar" : audio.currentTime && !audio.ended ? "Continuar" : "Ouvir";
    button.setAttribute("aria-label", action + " " + title);
    button.querySelector("small").textContent = playing ? "Tocando" : track.heard ? "Ouvida ✓" : action;
    const progress = audio.currentTime / audio.duration || 0;
    bars.forEach((bar, i) => bar.classList.toggle("passed", i < bars.length * progress));
  }
  function failed() {
    if (!tracks.includes(track)) return;
    $("#error").textContent = "Não foi possível tocar a leitura " + side + ". Toque nela para tentar de novo.";
  }
  audio.onplay = audio.onpause = audio.ontimeupdate = paint;
  audio.onended = () => {
    track.heard = true;
    paint();
    update();
  };
  audio.onerror = failed;
  button.onclick = async () => {
    if (!audio.paused) return audio.pause();
    tracks.forEach((other) => { if (other !== track) other.audio.pause(); });
    $("#error").textContent = "";
    if (audio.error) audio.load();
    try {
      await audio.play();
    } catch (error) {
      if (error.name !== "AbortError") failed();
    }
  };
  audio.src = trial[trial.presentation[side]];
  paint();
  $(".pair").append(button);
  return track;
}

function current() {
  return session.trials.find((row) => !row.vote);
}

function show(moveFocus = false) {
  tracks.forEach(({ audio }) => {
    audio.pause();
    audio.onerror = audio.onended = null;
    audio.removeAttribute("src");
    audio.load();
  });
  tracks = [];
  $(".pair").replaceChildren();
  $("#error").textContent = "";
  $("#restart").hidden = false;
  const trial = current();
  $("#trial").hidden = !trial;
  $("#done").hidden = !!trial;
  const count = session.trials.length;
  if (!trial) {
    $("#summary").textContent = "Você avaliou " + count + (count === 1 ? " par." : " pares.") +
      " Baixe o arquivo para guardar suas respostas antes de iniciar outra escuta.";
    if (moveFocus) $("#done h2").focus();
    return;
  }
  const index = session.trials.indexOf(trial);
  $("#progress").textContent = "Par " + (index + 1) + " de " + count;
  $("#fill").style.width = (100 * (index + 1) / count) + "%";
  $("#context").textContent = trial.voice + " · " + trial.emotion;
  $("#line").textContent = trial.text;
  tracks = ["A", "B"].map((side) => player(trial, side));
  update();
  if (moveFocus) $("#context").focus();
}

choices.forEach((button) => {
  button.onclick = () => {
    const trial = current();
    if (!trial || !tracks.every((track) => track.heard)) return;
    trial.vote = button.value;
    trial.selected = trial.vote === "tie" ? "tie" : trial.presentation[trial.vote];
    persist();
    show(true);
  };
});

$("#save").onclick = () => {
  const link = document.createElement("a");
  const blob = new Blob([JSON.stringify(session, null, 2)], { type: "application/json" });
  link.href = URL.createObjectURL(blob);
  link.download = "sopro-escuta.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
};

$("#restart").onclick = () => {
  if (!confirm("Uma nova escuta apaga as respostas deste navegador. Quer continuar?")) return;
  session = fresh();
  persist();
  show(true);
};

async function start() {
  const response = await fetch("/listening/trials.json");
  if (!response.ok) throw new Error();
  catalog = await response.json();
  if (!Array.isArray(catalog) || !catalog.length) throw new Error();
  for (const row of catalog) {
    if (row.id == null || !row.text || !row.emotion || !row.voice || !row.a || !row.b ||
        row.a === row.b || [row.a, row.b].some((url) => new URL(url, location.href).origin !== location.origin)) {
      throw new Error();
    }
  }
  if (new Set(catalog.map((row) => row.id)).size !== catalog.length) throw new Error();
  session = restore();
  persist();
  show();
}

start().catch(() => {
  $("#error").textContent = "Não foi possível abrir o teste. Confira as amostras locais e recarregue a página.";
});
