(() => {
  'use strict';
  const q = s => document.querySelector(s);
  const all = s => [...document.querySelectorAll(s)];
  // Keep the project prefix on Pages and resolve local previews on this machine.
  const start = q('[data-start-url]');
  const guide = q('a[data-guide]');
  if (start && guide) start.textContent = guide.href;
  window.copyAgentOpt = async function(button, text) {
    const version = button.copyVersion = (button.copyVersion || 0) + 1;
    clearTimeout(button.timer);
    const label = button.querySelector('span') || button;
    const reset = label.dataset.original || label.textContent;
    label.dataset.original = reset;
    try {
      await navigator.clipboard.writeText(text);
      if (button.copyVersion !== version) return;
      label.textContent = 'Copied!';
    } catch {
      if (button.copyVersion !== version) return;
      const field = document.createElement('textarea');
      field.readOnly = true;
      field.setAttribute('aria-label', 'Copy this text');
      field.value = text;
      button.after(field);
      field.focus();
      field.select();
      let copied = false;
      try { copied = document.execCommand('copy'); } catch { /* Manual copy below */ }
      if (copied) { field.remove(); button.focus({preventScroll:true}); label.textContent = 'Copied!'; }
      else { label.textContent = 'Select text below'; field.onblur=()=>field.remove(); }
    }
    button.timer = setTimeout(()=>label.textContent=reset,2400);
  };
  all('.ao-copy').forEach(button => button.onclick = () => {
    const prompt = button.closest('.ao-copybox').querySelector('.ao-instruction').textContent.trim();
    window.copyAgentOpt(button, prompt);
  });
  const demo = q('#walkthrough');
  if (demo) {
    all('.ao-chapters button').forEach(button => {
      button.addEventListener('click', () => {
        demo.currentTime = Number(button.dataset.seek);
        demo.scrollIntoView({block: 'center'});
        demo.focus({preventScroll: true});
        demo.play().catch(() => demo.focus());
      });
    });
  }
  if(q('.ao-tabs')){
    function switchRoute(){
      // Search results and heading permalinks can target content inside a hidden route.
      let id = location.hash.slice(1);
      try { id = decodeURIComponent(id); } catch { /* Treat malformed hashes as unknown. */ }
      const target = document.getElementById(id);
      const section = target?.closest('.ao-route');
      const route = section?.id || 'agent';
      all('.ao-route').forEach(section => section.hidden = section.id !== route);
      all('[data-route]').forEach(button => button.setAttribute('aria-pressed',String(button.dataset.route===route)));
      if (section && target !== section) target.scrollIntoView({block:'start'});
    }
    all('[data-route]').forEach(button => button.onclick = () => {
      history.replaceState(null,'','#'+button.dataset.route);
      switchRoute();
    });
    switchRoute();
    window.addEventListener('hashchange',switchRoute);
  }
})();
