// The cameras are fixed to the robot. Keep the stereo display in the room so head
// tracking stays responsive even when the next pair of images is still in transit.
const vertex = `#version 300 es
uniform mat4 projection, view, anchor;
uniform vec2 size;
uniform float shift;
out vec2 uv;
void main() {
  vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  uv = vec2(p.x * (1.0 - 2.0 * abs(shift)) + abs(shift) + shift, 1.0 - p.y);
  gl_Position = projection * view * anchor * vec4((p - 0.5) * size, -1.45, 1.0);
}`;
const fragment = `#version 300 es
precision highp float;
uniform sampler2D picture;
in vec2 uv;
out vec4 colour;
void main() { colour = texture(picture, uv); }`;

function screen(gl) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  const location = name => gl.getUniformLocation(program, name);
  const proj = location("projection"), view = location("view"), origin = location("anchor");
  const size = location("size"), shift = location("shift");
  const textures = Array.from({length:3}, () => {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    for (const key of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D, key, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    return texture;
  });
  function draw(slot, w, h, offset) {
    gl.bindTexture(gl.TEXTURE_2D, textures[slot]);
    gl.uniform2f(size, w, h);
    gl.uniform1f(shift, offset);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  return {
    upload(i, image) {
      gl.bindTexture(gl.TEXTURE_2D, textures[i]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    },
    paint(pose, layer, anchor, stereo, ready, spectator) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.clearColor(.022, .039, .06, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      for (const eye of pose.views) {
        const r = layer.getViewport(eye);
        gl.viewport(r.x, r.y, r.width, r.height);
        gl.uniformMatrix4fv(proj, false, eye.projectionMatrix);
        gl.uniformMatrix4fv(view, false, eye.transform.inverse.matrix);
        const right = stereo && eye.eye === "right";
        if (spectator && ready) {
          // Reproject the last wide camera image at the headset's current orientation.
          // Translations and IPD are already in the streamed pair.
          spectator.set(eye.transform.matrix.subarray(12, 15), 12);
          gl.uniformMatrix4fv(origin, false, spectator);
          draw(right ? 1 : 0, 4.93, 4.93, 0);  // 2 * 1.45 m * 1.7 overscan
          gl.uniformMatrix4fv(origin, false, pose.transform.matrix);
          draw(2, 2.65, 1.77, 0);
        } else {
          gl.uniformMatrix4fv(origin, false, anchor);
          // 12 cm baseline and 90° horizontal FOV. Set zero screen disparity at 2 m.
          if (ready) draw(right ? 1 : 0, 1.92, 1.92, stereo ? (right ? -.015 : .015) : 0);
          draw(2, 3.84, 2.56, 0);
        }
      }
    },
    close() {
      textures.forEach(t => gl.deleteTexture(t));
      gl.deleteProgram(program);
    }
  };
}

function hud() {
  const canvas = document.createElement("canvas");
  canvas.width = 1536;
  canvas.height = 1024;
  const ctx = canvas.getContext("2d");
  const mint = "#69e1c1", muted = "#b2c0d0", white = "#f5f9ff";
  function box(x, y, w, h) {
    ctx.fillStyle = "#17232f";
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 18);
    ctx.fill();
  }
  function text(str, x, y, colour = white, size = 28, align = "left") {
    ctx.textAlign = align;
    ctx.fillStyle = colour;
    ctx.font = "600 " + size + "px system-ui,sans-serif";
    ctx.fillText(str, x, y);
  }
  return (head, depth, rows, title, status, warning) => {
    ctx.clearRect(0, 0, 1536, 1024);
    if (head.view === "god") {
      box(454, 0, 628, 64);
      text("God mode  ·  " + status, 768, 43, mint, 30, "center");
      box(300, 960, 936, 64);
      text("A  Exit     Y  Find robot     L grip  Pause / resume     B  Depth     X  Data", 768, 1002, white, 26, "center");
    } else {
      box(384, 32, 768, 80);
      text(title, 410, 83, white, 34);
      text(status, 1126, 82, warning ? "#ffce79" : mint, 28, "right");
      box(384, 912, 768, 80);
      text("Hold right trigger   ·   Left stick to drive and turn", 768, 962, muted, 28, "center");
      box(28, 292, 326, 432);
      text("SIMULATOR", 54, 346, mint, 24);
      text(head.scene, 54, 397, white, 32);
      ["A   Camera", "B   Head depth", "X   Telemetry", "Y   Recenter", "R stick   Tilt"].forEach(
        (s, i) => text(s, 54, 465 + i * 53, muted, 28));
    }
    if (depth) {
      box(1182, 94, 326, 405);
      text("HEAD DEPTH", 1208, 142, mint, 24);
      ctx.drawImage(depth, 1217, 162, 256, 256);
      text("0.25 m", 1208, 465, "#ff996b", 24);
      text("4 m+", 1482, 465, "#76baff", 24, "right");
      text("→", 1345, 465, muted, 26, "center");
    }
    if (rows.length) {
      const y = depth ? 520 : 310;
      box(1182, y, 326, 400);
      text("TELEMETRY", 1208, y + 52, mint, 24);
      rows.forEach(([key, value], i) => {
        text(key, 1208, y + 108 + 51*i, muted);
        text(value, 1482, y + 108 + 51*i, white, 28, "right");
      });
    }
    return canvas;
  };
}

const axis = v => Math.sign(v || 0) * Math.min(1, Math.max(0, (Math.abs(v || 0) - .15) / .85));
export function controls(sources) {
  let left, right;
  for (const source of sources) {
    if (source.gamepad?.mapping !== "xr-standard" || source.hand) continue;
    if (source.handedness === "left") left = source.gamepad;
    if (source.handedness === "right") right = source.gamepad;
  }
  return {
    buttons: [right, left].flatMap(pad => [4, 5].map(i => !!pad?.buttons[i]?.pressed)),
    walk: {forward:-axis(left?.axes[3]), side:axis(left?.axes[2]), snap:axis(right?.axes[2]),
      grip:!!left?.buttons[1]?.pressed},
    motion: left && right ? {held:right.buttons[0]?.value > .65, drive:-axis(left.axes[3]),
      turn:axis(left.axes[2]), tilt:axis(right.axes[3])} : null
  };
}

export function captureRotation(pose) {
  const [, , , a,b,c, d,e,f] = pose;
  return new Float32Array([a,b,c,0, d,e,f,0, b*f-c*e,c*d-a*f,a*e-b*d,0, 0,0,0,1]);
}

export async function startVR(actions) {
  const session = await navigator.xr.requestSession("immersive-vr", {optionalFeatures:["local-floor"]});
  let renderer, input = null, lastInput = 0, lastImage = 0, stereo = false;
  let anchor, previous = [], stalled = false, active = true;
  let spectator, observer, snap = 0, snapped = false, grip = false;
  session.addEventListener("end", () => {
    active = false;
    renderer?.close();
    actions.exitVR();
  });
  function suspend() {
    input = null;
    observer = null;
    actions.stop();
  }
  session.addEventListener("visibilitychange", suspend);
  session.addEventListener("inputsourceschange", suspend);
  try {
    const gl = document.createElement("canvas").getContext("webgl2", {alpha:false, antialias:false, xrCompatible:true});
    if (!gl) throw Error("WebGL 2 is required");
    await gl.makeXRCompatible();
    const layer = new XRWebGLLayer(session, gl);
    session.updateRenderState({baseLayer:layer});
    let floor = true;
    const space = await session.requestReferenceSpace("local-floor").catch(() => {
      floor = false;
      return session.requestReferenceSpace("local");
    });
    space.addEventListener("reset", () => { anchor = null; actions.find(); suspend(); });
    renderer = screen(gl);
    const overlay = hud();
    let hudKey;
    function warn(message) {
      hudKey = null;
      renderer.upload(2, overlay({scene:"Quest 3"}, null, [], "Video paused", message, true));
    }
    warn("Connecting…");
    const bindings = [actions.cycle, () => actions.toggle("depth"), () => actions.toggle("data"),
      () => { if (actions.observing()) actions.find(); else anchor = null; }];

    function draw(time, frame) {
      session.requestAnimationFrame(draw);
      const pose = frame.getViewerPose(space);
      if (!pose || session.visibilityState !== "visible") {
        suspend();
        return;
      }
      const now = performance.now();
      if (!stalled && now - lastImage > 350 && lastImage) {
        stalled = true;
        suspend();
        warn("Waiting for stream");
      }
      const {buttons, motion, walk} = controls(session.inputSources);
      buttons.forEach((pressed, i) => { if (pressed && !previous[i]) bindings[i](); });
      previous = buttons;
      const god = actions.observing();
      if (god && walk.grip && !grip) actions.pause();
      grip = walk.grip;
      if (god && !snapped && Math.abs(walk.snap) > .65) {
        snap += Math.sign(walk.snap);
        snapped = true;
      }
      if (Math.abs(walk.snap) < .25) snapped = false;
      if (god) {
        const m = pose.transform.matrix;
        const [l, r] = pose.views.map(v => v.transform.position);
        const ipd = r ? Math.hypot(l.x-r.x, l.y-r.y, l.z-r.z) : .064;
        observer = {forward:walk.forward, side:walk.side, snap, ipd:ipd || .064,
          pose:[m[12], m[13] + (floor ? 0 : 1.62), m[14], m[0],m[1],m[2], m[4],m[5],m[6]]};
      }
      input = stalled || god ? null : motion;
      lastInput = now;
      // Keep the screen level. Y places it in front of the viewer again.
      if (!anchor || god) {
        const m = pose.transform.matrix;
        const yaw = Math.atan2(m[8], m[10]) / 2;
        anchor = new XRRigidTransform(pose.transform.position,
          {x:0, y:Math.sin(yaw), z:0, w:Math.cos(yaw)}).matrix;
      }
      renderer.paint(pose, layer, anchor, stereo, !!lastImage && !stalled, spectator);
    }
    if (!active) throw Error("Session ended");
    session.requestAnimationFrame(draw);
    return {
      input: () => performance.now() - lastInput < 150 ? input : null,
      observer: () => performance.now() - lastInput < 150 ? observer : null,
      update(images, head, rows, name, label, warning, captured) {
        spectator = captured ? captureRotation(captured) : null;
        stereo = head.stereo;
        renderer.upload(0, images[0]);
        if (stereo) renderer.upload(1, images[1]);
        const key = JSON.stringify([head.scene, rows, name, label, head.depth]);
        if (head.depth || key !== hudKey) {
          renderer.upload(2, overlay(head, head.depth ? images.at(-1) : null, rows, name, label, warning));
          hudKey = key;
        }
        lastImage = performance.now();
        stalled = false;
      }
    };
  } catch (err) {
    if (active) await session.end();
    throw err;
  }
}
