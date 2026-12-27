(() => {
  'use strict';
  const q = s => document.querySelector(s);
  const all = s => [...document.querySelectorAll(s)];
  const source = q('#ao-measurements');
  if (source) window.agentOptExamples = JSON.parse(source.textContent);
  // Keep the project prefix on Pages and resolve local previews on this machine.
  const start = q('[data-start-url]');
  const guide = q('a[data-guide]');
  if (start && guide) start.textContent = guide.href;
  window.copyAgentOpt = async function(button, text) {
    const label = button.querySelector('span') || button;
    const reset = label.dataset.original || label.textContent;
    label.dataset.original = reset;
    try {
      await navigator.clipboard.writeText(text);
      label.textContent = 'Copied!';
    } catch {
      const field = document.createElement('textarea');
      field.readOnly = true;
      field.setAttribute('aria-label', 'Copy this text');
      field.value = text;
      button.parentElement.after(field);
      field.select();
      if (document.execCommand('copy')) { field.remove(); label.textContent = 'Copied!'; }
      else { label.textContent = 'Select text below'; field.onblur=()=>field.remove(); }
    }
    clearTimeout(button.timer);
    button.timer = setTimeout(()=>label.textContent=reset,2400);
  };
  all('.ao-copy').forEach(button => button.onclick = () => {
    const prompt = button.closest('.ao-copybox').querySelector('.ao-instruction').textContent.trim();
    window.copyAgentOpt(button, prompt);
  });
  if(q('.ao-tabs')){
    function switchRoute(){
      const route = ['#cli','#python'].includes(location.hash) ? location.hash.slice(1) : 'agent';
      all('.ao-route').forEach(section => section.hidden = section.id !== route);
      all('[data-route]').forEach(button => button.setAttribute('aria-pressed',String(button.dataset.route===route)));
    }
    all('[data-route]').forEach(button => button.onclick = () => {
      history.replaceState(null,'','#'+button.dataset.route);
      switchRoute();
    });
    switchRoute();
    window.addEventListener('hashchange',switchRoute);
  }
})();
