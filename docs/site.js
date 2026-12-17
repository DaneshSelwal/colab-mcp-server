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
