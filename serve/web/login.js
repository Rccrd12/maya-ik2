// serve/web/login.js - the sign-in page (login.html): asks the server what it needs (GET api/login: the mode, whether this
// device may sign in at all, a lockout's wait), sends it (POST api/login: an HttpOnly cookie comes back) and opens the app.
const $ = (id) => document.getElementById(id);
const WHAT = {pin: ["PIN", "Enter the PIN to use Mantissa on this device."],
              password: ["Password", "Enter the password to use Mantissa on this device."],
              apikey: ["API key", "Enter Mantissa's API key (Settings › Use on your phone, on the PC) to use it on this device."]};
let timer = null;

function wait(s) {
  const msg = $("msg"), go = $("go");
  clearInterval(timer);
  go.disabled = true; msg.className = "signin__msg is-wait";
  const end = Date.now() + s * 1000;
  const tick = () => {
    const left = Math.ceil((end - Date.now()) / 1000);
    if (left <= 0) { clearInterval(timer); go.disabled = false; msg.textContent = ""; msg.className = "signin__msg"; $("secret").focus(); return; }
    msg.textContent = `Too many wrong tries. Try again in ${left} s.`;
  };
  tick(); timer = setInterval(tick, 500);
}

async function start() {
  let st;
  try { st = await (await fetch("api/login", {cache: "no-store"})).json(); } catch (e) { $("msg").textContent = "Mantissa can't be reached."; return; }
  if (!st.needed) { location.replace("./"); return; }
  if (!st.allowed) {
    document.querySelector(".signin").classList.add("is-refused");
    $("lead").textContent = "Mantissa can't be used from here.";
    $("msg").textContent = st.message.charAt(0).toUpperCase() + st.message.slice(1) + ".";
    $("foot").textContent = "At home, connect to the same Wi-Fi as the PC; away, use Tailscale.";
    return;
  }
  const [label, lead] = WHAT[st.mode] || WHAT.password;
  $("label").textContent = label; $("lead").textContent = lead;
  const f = $("secret");
  if (st.mode === "pin") { f.inputMode = "numeric"; f.pattern = "[0-9]*"; f.maxLength = 8; f.classList.add("is-pin"); f.autocomplete = "off"; }
  if (st.mode === "apikey") $("foot").textContent = "This device stays signed in until the key changes.";
  if (st.wait > 0) wait(st.wait); else f.focus();
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = $("secret"), msg = $("msg"), go = $("go");
  if (!f.value) { f.focus(); return; }
  go.disabled = true; msg.textContent = ""; msg.className = "signin__msg";
  try {
    const r = await fetch("api/login", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({secret: f.value})});
    const out = await r.json().catch(() => ({}));
    if (r.ok) { location.replace("./" + location.hash); return; }
    f.value = ""; f.focus();
    if (r.status === 429) { wait(+r.headers.get("Retry-After") || 30); return; }
    const m = (out.error && out.error.message) || `HTTP ${r.status}`;
    msg.textContent = m.charAt(0).toUpperCase() + m.slice(1) + "." + (out.left > 0 && out.left < 5 ? ` ${out.left} ${out.left === 1 ? "try" : "tries"} left before a pause.` : "");
  } catch (err) { msg.textContent = "Mantissa can't be reached."; }
  go.disabled = false;
});
start();
