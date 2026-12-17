const search = document.querySelector("#search");
const rows = Array.from(document.querySelectorAll("dl div"));
function filter() {
  const query = search.value.trim().toLowerCase();
  let count = 0;
  for (const row of rows) {
    row.hidden = !row.textContent.toLowerCase().includes(query);
    if (!row.hidden) count++;
  }
  document.querySelector("#count").textContent = count + " of " + rows.length + " tools";
}
search.addEventListener("input", filter);
filter();

const copy = document.querySelector(".copy");
if (navigator.clipboard?.writeText) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.querySelector(".shell").textContent);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select and copy the commands above";
    }
    setTimeout(() => { copy.textContent = "Copy install commands"; }, 2500);
  });
}
