const search = document.querySelector("#search");
if (search) {
  const rows = Array.from(document.querySelectorAll("dl div"));
  const count = document.querySelector("#count");
  const filter = () => {
    const query = search.value.trim().toLowerCase();
    let shown = 0;
    for (const row of rows) {
      row.hidden = !row.textContent.toLowerCase().includes(query);
      if (!row.hidden) shown++;
    }
    count.textContent = shown + " of " + rows.length + " tools";
  };
  search.addEventListener("input", filter);
  filter();
}

if (navigator.clipboard?.writeText) {
  for (const block of document.querySelectorAll("pre.shell")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.textContent = "Copy";
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(block.textContent);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Select and copy the text above";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 2500);
    });
    block.after(button);
  }
}
