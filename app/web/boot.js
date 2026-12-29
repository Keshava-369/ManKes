"use strict";
/* Opening animation, about 1.8 seconds: raw, unsorted data gathers into the left half of the mark,
   the slash cuts down, the K forms in its wake, then the mark grows a little and gives way to the app.
   A click or a key skips it. With "reduce motion" set, the mark is only shown briefly. */
(() => {
  const boot = document.getElementById("boot");
  if (!boot) return;
  let left = false;
  const remove = () => boot.remove();
  const leave = ms => {
    if (left) return;
    left = true;
    boot.style.pointerEvents = "none";
    boot.animate([{ opacity: getComputedStyle(boot).opacity }, { opacity: 0 }], { duration: ms, fill: "forwards" }).finished.then(remove, remove);
  };
  boot.addEventListener("pointerdown", () => leave(140));
  addEventListener("keydown", () => leave(140), { once: true });
  setTimeout(remove, 5000);                                   // never leave the app covered
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    boot.classList.add("still");
    setTimeout(() => leave(200), 500);
    return;
  }

  const $ = id => document.getElementById(id);
  const play = (el, frames, delay, duration, easing = "linear") => el.animate(frames, { delay, duration, easing, fill: "both" });
  const between = (a, b) => a + Math.random() * (b - a);
  const move = (x, y, turn, size) => `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) rotate(${turn.toFixed(0)}deg) scale(${size.toFixed(2)})`;

  const start = () => {
    // noise: empty values, duplicates and stray points that get cleaned away
    const noise = $("bootNoise"), NS = "http://www.w3.org/2000/svg";
    for (let i = 0; i < 30; i++) {
      const round = i % 3 === 0, hollow = i % 4 === 0, s = between(9, 20);
      const el = document.createElementNS(NS, round ? "circle" : "rect");
      const x = between(-135, 330), y = between(-70, 380);
      if (round) { el.setAttribute("cx", x); el.setAttribute("cy", y); el.setAttribute("r", s / 2); }
      else { el.setAttribute("x", x); el.setAttribute("y", y); el.setAttribute("width", s); el.setAttribute("height", s); el.setAttribute("rx", 3); }
      if (hollow) { el.setAttribute("fill", "none"); el.setAttribute("stroke", "#fff"); el.setAttribute("stroke-width", "2"); }
      noise.append(el);
      play(el, [{ opacity: 0, transform: move(0, 0, 0, 1) }, { opacity: between(.25, .6), transform: move(between(-14, 14), between(-14, 14), between(-30, 30), 1), offset: .35 },
        { opacity: 0, transform: move(between(-50, -10), between(-30, 30), between(-90, 90), .2) }], between(0, 140), between(560, 760), "ease-in-out");
    }
    // the data: scattered first, then sorted into place
    boot.querySelectorAll(".p").forEach(el => {
      const dx = between(-150, 190), dy = between(-150, 170), turn = between(-160, 160), size = between(.55, 1.45);
      play(el, [{ opacity: 0, transform: move(dx, dy, turn, size) },
        { opacity: 1, transform: move(dx + between(-18, 18), dy + between(-18, 18), turn * 1.15, size), offset: .3 },
        { opacity: 1, transform: move(0, 0, 0, 1) }], between(0, 90), 760, "cubic-bezier(.55,0,.15,1)");
    });
    play($("bootData"), [{ opacity: 0 }, { opacity: 1 }], 830, 120);
    play($("bootCells"), [{ opacity: 1 }, { opacity: 0 }], 900, 100);
    // the slash cuts down, then the K forms in its wake
    play($("bootSlash"), [{ opacity: 1 }, { opacity: 1 }], 840, 1);
    play($("bootSlashWipe"), [{ transform: "translate(0px, -340px)" }, { transform: "translate(0px, 0px)" }], 850, 250, "cubic-bezier(.6,0,.8,.6)");
    play($("bootK"), [{ opacity: 0 }, { opacity: 1 }], 1089, 1);
    play($("bootKWipe"), [{ transform: "translate(0px, 0px)" }, { transform: "translate(300px, 0px)" }], 1090, 340, "cubic-bezier(.2,.6,.3,1)");
    play($("bootBlade"), [{ opacity: 0, transform: "translate(0px, 0px)" }, { opacity: .55, offset: .2 }, { opacity: 0, transform: "translate(290px, 0px)" }], 1090, 340, "cubic-bezier(.2,.6,.3,1)");
    play($("bootWord"), [{ opacity: 0 }, { opacity: 1 }], 1270, 220, "ease-out");
    // grow a little and open the application
    play($("bootMark"), [{ transform: "scale(1)" }, { transform: "scale(1.15)" }], 1500, 350, "cubic-bezier(.4,0,.7,1)");
    setTimeout(() => leave(330), 1520);
  };
  requestAnimationFrame(() => requestAnimationFrame(start));
})();
