import { startVR } from "./xr.js";

const $ = id => document.getElementById(id);
const cameras = [...document.querySelectorAll("[data-view]")];
const state = {client: crypto.randomUUID(), view: "eyes", depth: false, data: false};
const feed = $("feed").getContext("2d");
const map = $("map").getContext("2d");
const keys = new Set();
let paused = false, reset = 0;
const observing = () => state.view === "god";
let vr = null, immersive = false, ticket, received = 0, connected = false;
let armed = false, needRelease = true, lastCount = performance.now(), count = 0;

function camera(name) {
  if (observing() !== (name === "god")) {
    stop();
    reset++;
    paused = false;
    $("pause").textContent = "Pause patrol";
  }
  state.view = name;
  for (const b of cameras) b.setAttribute("aria-pressed", b.dataset.view === name);
  $("patrol").hidden = !observing();
  guide();
}
function pause() {
  paused = !paused;
  $("pause").textContent = paused ? "Resume patrol" : "Pause patrol";
}
$("pause").onclick = pause;
$("find").onclick = () => reset++;
for (const b of cameras) b.onclick = () => camera(b.dataset.view);
function toggle(name) {
  const on = state[name] = !state[name];
  $(name).checked = on;
  $(name === "depth" ? "depthBox" : "metrics").hidden = !on;
  if (name === "depth") map.clearRect(0, 0, 256, 256);
  else $("metrics").replaceChildren();
}
for (const name of ["depth", "data"]) $(name).onchange = () => toggle(name);

function disarm() {
  armed = false;
  needRelease = true;
  ticket = null;
}
function stop() {
  disarm();
  keys.clear();
}
window.addEventListener("blur", stop);
window.addEventListener("pagehide", stop);
document.addEventListener("visibilitychange", stop);
document.addEventListener("click", e => {
  // Keep Space available for driving after a pointer click. Keep keyboard focus for Tab users.
  if (e.detail && e.target.closest("button,label")) document.activeElement.blur();
});
window.addEventListener("keydown", e => {
  if (immersive || e.altKey || e.ctrlKey || e.metaKey) return;
  if (observing() && ["Space","KeyR","ArrowLeft","ArrowRight"].includes(e.code)) {
    if (e.code === "Space" && e.target.matches("button:focus-visible,input:focus-visible")) return;
    e.preventDefault();
    if (e.repeat) return;
    if (e.code === "Space") return pause();
    if (e.code === "KeyR") { reset++; return; }
    keys.add(e.code);
  } else if (["Space", "ArrowUp", "ArrowDown", "KeyW", "KeyS", "KeyA", "KeyD"].includes(e.code)) {
    if (e.code === "Space" && e.target.matches("button:focus-visible,input:focus-visible")) return;
    e.preventDefault();
    if (!e.repeat) keys.add(e.code);
  }
});
window.addEventListener("keyup", e => keys.delete(e.code));
const pair = (a, b) => Number(keys.has(a)) - Number(keys.has(b));

function command() {
  if (observing()) {
    const walk = vr ? vr.observer() : {
      forward:pair("KeyW","KeyS"), side:pair("KeyD","KeyA"),
      turn:pair("ArrowRight","ArrowLeft"), tilt:pair("ArrowDown","ArrowUp")
    };
    if (!walk) return null;
    return {...state, ticket, observer:{...walk, reset, pause:paused}};
  }
  const input = immersive ? vr?.input() : {
    held: keys.has("Space"), drive: pair("KeyW","KeyS"), turn: pair("KeyD","KeyA"),
    tilt: pair("ArrowDown","ArrowUp")
  };
  if (!input || performance.now() - received > 350 || (document.hidden && !vr)) disarm();
  else if (!input.held) {
    needRelease = false;
    armed = false;
  } else if (!needRelease && ticket) armed = true;
  return {...state, ticket, ...(armed ? input : {held: false})};
}

function status(text, ok) {
  $("status").textContent = text;
  $("status").classList.toggle("ok", ok);
}

function metrics(data) {
  if (data.x === undefined) return [];
  return [["X", data.x.toFixed(2) + " m"], ["Z", data.z.toFixed(2) + " m"],
          ["Yaw", Math.round(data.yaw) % 360 + "°"], ["Tilt", Math.round(data.pitch) + "°"],
          ["Lift", data.lift.toFixed(2) + " m"], ["Gap", Math.round(data.gap) + " mm"]];
}

async function decode(response) {
  if (!response.ok) throw new Error(await response.text());
  const bytes = await response.arrayBuffer();
  let pos = new DataView(bytes).getUint32(0) + 4;
  const head = JSON.parse(new TextDecoder().decode(bytes.slice(4, pos)));
  const images = await Promise.all(head.sizes.map(size => {
    const start = pos;
    pos += size;
    return createImageBitmap(new Blob([bytes.slice(start, pos)], {type:"image/jpeg"}));
  }));
  return {head, images};
}

function display(head, images, packet) {
  if (head.view !== state.view || (head.view === "god" && !!vr !== !!packet.observer.pose)) return;
  const now = performance.now();
  if (head.status === "paused" || now - received > 350) disarm();
  ticket = head.ticket;
  received = now;
  connected = true;
  const name = cameras.find(b => b.dataset.view === head.view).textContent;
  const rows = metrics(head.data);
  const warning = head.status === "blocked" || head.status === "paused";
  const label = head.task || {ready:"Live", moving:"Moving", blocked:"Path blocked", paused:"Release to resume"}[head.status];
  status(label, !warning);
  $("message").hidden = true;
  $("scene").textContent = observing() && head.scene === "Test card" ? "Practice room" : head.scene;
  $("title").textContent = name;
  $("format").textContent = observing() ? "Free viewpoint" : head.stereo ? "Left eye preview" : "Camera";
  $("enter").disabled = !immersive || !!vr;
  count++;
  if (now - lastCount >= 1000) {
    $("rate").textContent = Math.round(1000 * count / (now - lastCount)) + " fps";
    count = 0;
    lastCount = now;
  }
  if (vr) {
    vr.update(images, head, rows, name, label, warning, packet.observer?.pose);
    return;
  }
  feed.drawImage(images[0], 0, 0, 640, 640);
  if (head.depth && state.depth) map.drawImage(images.at(-1), 0, 0, 256, 256);
  if (state.data) $("metrics").replaceChildren(...rows.flatMap(([key, value]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = key;
    dd.textContent = value;
    return [dt, dd];
  }));
}

// One round trip at a time. A slow network cannot accumulate a queue of drive requests.
async function stream() {
  if (document.hidden && !vr) return setTimeout(stream, 200);
  const start = performance.now();
  let wait = 40;
  try {
    const packet = command();
    if (!packet) return setTimeout(stream, 40);
    const response = await fetch("/frame", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(packet), signal:AbortSignal.timeout(4000)});
    const {head, images} = await decode(response);
    try {
      display(head, images, packet);
    } finally {
      images.forEach(im => im.close());
    }
    if (!packet.held && !immersive && !observing()) wait = 85;
  } catch (err) {
    stop();
    connected = false;
    status("Paused", false);
    $("enter").disabled = true;
    $("message").hidden = false;
    $("message").textContent = err.message + " · Retrying…";
    wait = 1000;
  }
  setTimeout(stream, Math.max(0, wait - (performance.now() - start)));
}

function exitVR() {
  stop();
  vr = null;
  $("enter").disabled = !connected || !immersive;
}
$("enter").onclick = async () => {
  stop();
  $("enter").disabled = true;
  try {
    vr = await startVR({
      cycle() {
        const index = cameras.findIndex(b => b.dataset.view === state.view);
        camera(cameras[(index + 1) % cameras.length].dataset.view);
      },
      toggle, stop, exitVR, observing, pause, find: () => reset++
    });
  } catch (err) {
    exitVR();
    $("hint").textContent = "VR unavailable. " + err.message;
  }
};

async function init() {
  try {
    immersive = !!(await navigator.xr?.isSessionSupported("immersive-vr"));
  } catch { immersive = false; }
  if (!immersive) $("hint").textContent = "Desktop preview · Open this address in Quest Browser for stereo VR.";
  guide();
  stream();
}

function guide() {
  const rows = observing()
    ? immersive ? [["Walk / strafe","Left stick"], ["Snap turn","Right stick"], ["Pause patrol","Left grip"],
                   ["Find robot","Y"], ["Exit to eyes","A"]]
                : [["Walk / strafe","W A S D"], ["Look around","Arrows"], ["Pause patrol","Space"], ["Find robot","R"]]
    : immersive ? [["Enable motion","Hold R trigger"], ["Drive / turn","Left stick"],
                   ["Tilt head","Right stick"], ["Camera / depth","A / B"], ["Data / recenter","X / Y"]]
                : [["Enable motion","Hold Space"], ["Drive / turn","W S / A D"], ["Tilt head","↑ ↓"]];
  if (immersive) $("hint").textContent = observing() ? "Look around and walk with the headset or use the sticks."
    : "Hold the right trigger to move. Release to stop.";
  $("guide").replaceChildren(...rows.map(([action, key]) => {
    const p = document.createElement("p"), k = document.createElement("kbd");
    k.textContent = key;
    p.append(action, k);
    return p;
  }));
}
init();
