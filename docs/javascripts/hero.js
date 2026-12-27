(function () {
  var PALETTES = {
    slate: {accent: "#aba4ff", teal: "#5ddbbd", ring: 0.095, line: 0.33},
    default: {accent: "#5148e8", teal: "#0e9f8b", ring: 0.12, line: 0.32},
  };

  function getScheme() {
    var s = document.body && document.body.getAttribute("data-md-color-scheme");
    return s === "default" ? "default" : "slate";
  }

  function initHeroCanvas() {
    var canvas = document.getElementById("ao-hero-canvas");
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    var W, H, nodes, animId;
    var motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    var visible = true;
    var scheme = getScheme();
    var P = PALETTES[scheme];

    // Anchor two loose clusters to the margins, leaving the headline clear.
    // Positions are fractions of the hero width and height.
    var anchors = [
      [0.02,0.51], [0.07,0.32], [0.10,0.55], [0.06,0.73], [0.15,0.17],
      [0.17,0.41], [0.18,0.68], [0.24,0.78], [0.25,0.55], [0.29,0.14],
      [0.34,0.72], [0.27,0.91], [0.10,0.84], [0.20,0.29]
    ];
    var links = [[0,1],[0,2],[0,3],[1,2],[1,4],[1,5],[2,3],[2,5],[2,6],
      [3,6],[3,12],[4,5],[4,13],[4,9],[5,6],[5,8],[5,13],[6,7],[6,8],
      [6,12],[7,8],[7,10],[7,11],[8,10],[9,13],[10,11],[11,12]];
    var sides = [1,-1];

    function resize() {
      var scale = Math.min(window.devicePixelRatio || 1, 2);
      W = canvas.clientWidth;
      H = canvas.clientHeight;
      canvas.width = Math.round(W * scale);
      canvas.height = Math.round(H * scale);
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      nodes = sides.map(function (side) {
        return anchors.map(function (point, i) {
          var phase = 2.4 * i + 1.8 * side;
          var x = point[0] * W;
          return {
            baseX: side === 1 ? x : W - x,
            baseY: (side === 1 ? point[1] : 1 - point[1] + 0.06 * Math.sin(phase)) * H,
            phase: phase, speed: 0.55 + 0.22 * Math.cos(phase),
            color: i % 4 === (side === 1 ? 2 : 1) ? "teal" : "accent",
            radius: (i === 2 || i === 6 ? 3.6 : 2.2 + 0.8 * Math.sin(phase)) * (W < 600 ? 0.76 : 1)
          };
        });
      });
    }

    function drawCluster(cluster, t) {
      var drift = Math.min(1, W / 840);
      cluster.forEach(function (node) {
        var angle = t * node.speed + node.phase;
        node.x = node.baseX + Math.cos(angle) * (6 + 11 * drift);
        node.y = node.baseY + Math.sin(angle * 0.83) * (7 + 7 * drift);
      });
      ctx.lineWidth = 1;
      links.forEach(function (pair) {
        var a = cluster[pair[0]], b = cluster[pair[1]];
        var distance = Math.hypot(a.x - b.x, a.y - b.y);
        ctx.globalAlpha = P.line * Math.max(0, 1 - distance / Math.max(215, W * 0.23));
        ctx.strokeStyle = P[a.color];
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      });
      cluster.forEach(function (node) {
        ctx.fillStyle = P[node.color];
        if (node.radius > 3) {
          ctx.globalAlpha = 0.1;
          ctx.beginPath();
          ctx.arc(node.x, node.y, node.radius * 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 0.68 + 0.13 * Math.sin(t + node.phase);
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.globalAlpha = 1;
    }

    function draw(t) {
      ctx.clearRect(0, 0, W, H);
      ctx.lineWidth = 0.9;
      ctx.strokeStyle = P.accent;
      [55, 120, 210, 320, 450].forEach(function (r, i) {
        ctx.globalAlpha = P.ring - i * 0.015;
        ctx.beginPath();
        ctx.arc(W / 2, H / 2, r, 0, Math.PI * 2);
        ctx.stroke();
      });
      ctx.globalAlpha = 1;
      nodes.forEach(function (cluster) { drawCluster(cluster, t); });

      if (visible && !motion.matches) {
        animId = requestAnimationFrame(function (ms) {
          draw(ms * 0.001);
        });
      }
    }

    function refresh() {
      cancelAnimationFrame(animId);
      draw(motion.matches ? 0 : performance.now() * 0.001);
    }

    new ResizeObserver(function () {
      resize();
      refresh();
    }).observe(canvas.parentElement);
    new IntersectionObserver(function (entries) {
      visible = entries[0].isIntersecting;
      refresh();
    }).observe(canvas);
    motion.addEventListener("change", refresh);
    resize();
    refresh();

    // Watch for light/dark toggle
    var observer = new MutationObserver(function () {
      var newScheme = getScheme();
      if (newScheme !== scheme) {
        scheme = newScheme;
        P = PALETTES[scheme];
        refresh();
      }
    });
    observer.observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initHeroCanvas);
  } else {
    initHeroCanvas();
  }
})();
