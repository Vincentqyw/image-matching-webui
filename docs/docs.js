/* Lightweight client helpers: theme toggle, tabs, copy buttons, syntax tinting, scroll-spy */
(() => {
  // 1. Theme toggle
  const root = document.documentElement;
  const saved = localStorage.getItem("imcui-theme");
  if (saved === "light" || saved === "dark") {
    root.dataset.theme = saved;
  }
  const isDark = () =>
    root.dataset.theme
      ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;

  const themeBtn = document.getElementById("theme-toggle");
  const syncThemeIcon = () => {
    if (!themeBtn) return;
    themeBtn.textContent = isDark() ? "☀" : "☾";
    themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
  };
  syncThemeIcon();
  themeBtn?.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("imcui-theme", next);
    syncThemeIcon();
    window.dispatchEvent(new Event("imcui-theme-change"));
  });

  // 2. Interactive tabs
  document.querySelectorAll("[data-tabs]").forEach((group) => {
    const buttons = group.querySelectorAll(".tab-btn");
    const panels = group.querySelectorAll(".tab-panel");
    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        buttons.forEach((b, i) => {
          b.classList.toggle("active", i === idx);
          b.setAttribute("aria-selected", String(i === idx));
        });
        panels.forEach((p, i) => {
          p.hidden = i !== idx;
        });
      });
    });
  });

  // 3. Copy buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent ?? "";
      try {
        await navigator.clipboard.writeText(code.trim());
        btn.textContent = "Copied ✓";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = "Copy";
          btn.classList.remove("copied");
        }, 1500);
      } catch {
        btn.textContent = "Failed";
      }
    });
  });

  // 4. Lightweight syntax highlighting (Python, Bash, JSON, YAML)
  const esc = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const highlight = (src, lang) => {
    const tokenRe =
      lang === "python"
        ? /(#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:from|import|def|return|for|in|if|else|as|with|True|False|None)\b|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*(?=\())/g
        : lang === "json"
          ? /("(?:\\.|[^"\\])*"\s*:|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\b\d+(?:\.\d+)?\b)/g
          : lang === "yaml"
            ? /(#[^\n]*|"(?:\\.|[^"\\])*"|^\s*[A-Za-z_][\w-]*:|(?<=:\s)(?:true|false)\b|\b\d+(?:\.\d+)?\b)/gm
            : /(#[^\n]*|"(?:\\.|[^"\\])*"|--?[A-Za-z][\w-]*|\b(?:pip|python|uvicorn|docker|docker-compose|git|conda|curl|imcui|cd)\b)/g;

    return esc(src).replace(tokenRe, (m) => {
      if (m.startsWith("#")) return `<span class="tok-cm">${m}</span>`;
      if (lang === "json" && m.endsWith(":"))
        return `<span class="tok-key">${m.slice(0, -1)}</span>:`;
      if (lang === "yaml" && m.trim().endsWith(":"))
        return `<span class="tok-key">${m}</span>`;
      if (m.startsWith('"') || m.startsWith("'")) return `<span class="tok-str">${m}</span>`;
      if (/^-?\d/.test(m)) return `<span class="tok-num">${m}</span>`;
      if (lang === "bash" && m.startsWith("-")) return `<span class="tok-num">${m}</span>`;
      if (
        /^(?:from|import|def|return|for|in|if|else|as|with|True|False|None|true|false|null|pip|python|uvicorn|docker|docker-compose|git|conda|curl|imcui|cd)$/.test(
          m,
        )
      ) {
        return `<span class="tok-kw">${m}</span>`;
      }
      return `<span class="tok-fn">${m}</span>`;
    });
  };

  document.querySelectorAll("pre code[data-lang]").forEach((el) => {
    el.innerHTML = highlight(el.textContent ?? "", el.dataset.lang);
  });

  // 5. Sidebar TOC scroll-spy
  const tocLinks = [...document.querySelectorAll(".toc-list a[href^='#']")];
  if (tocLinks.length) {
    const sections = tocLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);
    const updateActive = () => {
      let current = sections[0];
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= 130) current = sec;
      }
      tocLinks.forEach((a) =>
        a.classList.toggle("active", current && a.getAttribute("href") === `#${current.id}`),
      );
    };
    window.addEventListener("scroll", updateActive, { passive: true });
    updateActive();
  }
})();
