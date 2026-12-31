/* BitsAndBytes — sticky left sidebar TOC for long posts.
 *
 * Builds a fixed "On this page" nav from the post's h2/h3 headings,
 * highlights the current section while scrolling (scrollspy), keeps the
 * active entry visible inside the nav, and hides the inline kramdown TOC
 * when the sidebar is shown (wide viewports). No dependencies; if anything
 * is missing the page just keeps its inline TOC.
 *
 * See assets/css/toc-sidebar.css for the styling and the 72rem breakpoint.
 */
(function () {
  "use strict";

  var postBody = document.querySelector(".post-body");
  if (!postBody) return;

  var headings = Array.prototype.slice
    .call(postBody.querySelectorAll("h2, h3"))
    .filter(function (h) { return h.id; });
  if (headings.length < 4) return; /* too few sections to navigate */

  var WIDE = window.matchMedia("(min-width: 72rem)");

  /* --- build the sidebar --------------------------------------------- */

  var nav = document.createElement("nav");
  nav.className = "toc-sidebar";
  nav.setAttribute("aria-label", "On this page");

  var title = document.createElement("p");
  title.className = "toc-sidebar-title";
  title.textContent = "On this page";
  nav.appendChild(title);

  var rootUl = document.createElement("ul");
  nav.appendChild(rootUl);

  var currentLi = null; /* <li> of the current h2 */
  var currentSub = null; /* nested <ul> for its h3 children */

  headings.forEach(function (h) {
    var li = document.createElement("li");
    var a = document.createElement("a");
    a.href = "#" + h.id;
    /* clone the heading's inline content so <code> etc. survive */
    Array.prototype.forEach.call(h.childNodes, function (n) {
      a.appendChild(n.cloneNode(true));
    });
    li.appendChild(a);

    if (h.tagName === "H2") {
      rootUl.appendChild(li);
      currentLi = li;
      currentSub = null;
    } else if (currentLi) {
      if (!currentSub) {
        currentSub = document.createElement("ul");
        currentLi.appendChild(currentSub);
      }
      currentSub.appendChild(li);
    } else {
      rootUl.appendChild(li); /* stray h3 before any h2 */
    }
  });

  document.body.appendChild(nav);

  /* --- scrollspy ------------------------------------------------------ */

  var linkFor = {};
  Array.prototype.forEach.call(nav.querySelectorAll("a"), function (a) {
    linkFor[a.getAttribute("href").slice(1)] = a;
  });

  var activeLi = null;
  var ticking = false;

  function update() {
    ticking = false;
    var current = null;
    for (var i = 0; i < headings.length; i++) {
      if (headings[i].getBoundingClientRect().top <= 96) current = headings[i];
      else break;
    }
    var link = current ? linkFor[current.id] : null;
    var li = link ? link.parentElement : null;
    if (li === activeLi) return;
    if (activeLi) activeLi.classList.remove("active");
    activeLi = li;
    if (activeLi) {
      activeLi.classList.add("active");
      /* keep the active entry visible inside the (scrollable) nav */
      var r = link.getBoundingClientRect();
      var nr = nav.getBoundingClientRect();
      if (r.top < nr.top + 8 || r.bottom > nr.bottom - 8) {
        nav.scrollTop += r.top - nr.top - nr.height / 2;
      }
    }
  }

  window.addEventListener(
    "scroll",
    function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(update);
      }
    },
    { passive: true }
  );
  update();

  /* --- hide the inline TOC while the sidebar shows -------------------- */

  /* kramdown emits <ul id="markdown-toc"> preceded by a label <p>;
     the python-markdown preview emits <div class="toc">. Handle both. */
  var inlineToc =
    document.getElementById("markdown-toc") || postBody.querySelector(".toc");

  function syncInline() {
    if (!inlineToc) return;
    var hide = WIDE.matches;
    inlineToc.style.display = hide ? "none" : "";
    var prev = inlineToc.previousElementSibling;
    if (prev && prev.tagName === "P") {
      prev.style.display = hide ? "none" : "";
    }
  }

  if (WIDE.addEventListener) WIDE.addEventListener("change", syncInline);
  else if (WIDE.addListener) WIDE.addListener(syncInline);
  syncInline();
})();
