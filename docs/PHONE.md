# Use Mantissa on your phone

Mantissa is a web page, so a phone opens it like any site: at home on the same Wi-Fi, and away from home over
[Tailscale](https://tailscale.com), which links your own devices privately (no port to open on the router, nothing on
the public internet). Everything is set in the dashboard's **Settings > Use on your phone**, on the PC Mantissa runs on.
Back to the [README](../README.md).

## At home

1. Turn on **Let your phone reach Mantissa**. Mantissa then listens on every network of the PC, not only on itself
   (`0.0.0.0` instead of `127.0.0.1`, on the same port). It moves at once: the model stays loaded. Where the address
   can't be swapped while it runs, the page says so and offers to start Mantissa again (the model loads again).
2. Choose the **protection** (below) - a PIN is enough at home.
3. Scan the **At home** code with the phone's camera. The page shows one per network of the PC (Wi-Fi, Ethernet),
   leaving out virtual ones (WSL, Hyper-V, Docker, VirtualBox).

On Windows, the first time, Windows asks whether Python may use your networks: tick **Private networks** and choose
**Allow**. Your Wi-Fi must be a *Private* network in Windows' settings. If the prompt was dismissed, an admin PowerShell
allows the port:

```powershell
New-NetFirewallRule -DisplayName "Mantissa 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private
```

## Anywhere, with Tailscale

1. Install Tailscale on the PC and sign in ([tailscale.com/download](https://tailscale.com/download)).
2. Install Tailscale on the phone (App Store or Google Play) and sign in with the **same account**.
3. Either turn on the switch above and scan the **Tailscale** code (`http://<pc-name>:<port>/`), or - better - give
   Mantissa an HTTPS address. In the [admin console](https://login.tailscale.com/admin/dns), under DNS, turn on
   **MagicDNS** and **HTTPS Certificates**, then run once on the PC (8080: Mantissa's port, shown on the page):

   ```
   tailscale serve --bg 8080
   ```

   The page finds it (`tailscale serve status`) and shows `https://<pc-name>.<tailnet>.ts.net/` as the first code.
   Over HTTPS the phone can install Mantissa as an app, and the switch can stay off: Tailscale brings the phone to the
   PC itself. `tailscale serve --https=443 off` stops it.

**Funnel** (`tailscale funnel`) opens that address to the whole internet. Mantissa then refuses a PIN and no protection
for those requests: only a password or the API key work there.

## Protection

| Choice | Who can sign in | Notes |
| --- | --- | --- |
| None | home and Tailscale devices, without anything | never from the internet; a warning says so |
| PIN | home and Tailscale devices | 4 to 8 digits |
| Password | every device, also from the internet | 8 characters or more |
| API key | every device, also from the internet | the server's API key; made on the page when there is none |

- **This PC never signs in.** A request from `127.0.0.1` is the PC itself - unless a proxy on it brought it
  (`tailscale serve`, any reverse proxy): forwarding headers (`X-Forwarded-For`, `Forwarded`, `Tailscale-User-*`)
  make it remote, classed by the address the proxy appended.
- Another device gets only a sign-in page until it signs in. It then stays signed in for half a year, or until the PIN,
  the password or the key changes; **Sign out other devices** ends every other session at once.
- After 5 wrong tries an address waits 30 s, then twice as long after each further wrong try (up to an hour);
  20 wrong tries from anywhere pause every sign-in the same way. Wrong API keys from other devices count too.
- The PIN and the password are kept only as salted scrypt hashes, the sessions as hashes of their tokens, in
  `remote-access.json` beside the model configs (one file for every model). The page never receives them back.
- The protection, the switch and the key change only on the PC itself: a phone signed in can see the page and sign
  the other devices out, not turn the protection off.
- A page on another website that points its own name at your PC (DNS rebinding) is treated as the internet: it never
  gets in without a password or the key.

**Apps on other devices** (an OpenAI or Anthropic client on a laptop, a phone app) use the API key on `/v1/*`, as
before: `Authorization: Bearer <key>` or `x-api-key: <key>`. With a PIN or a password and no API key, only signed-in
browsers can use the API from other devices. The key guards this PC's API too, so the browser that made it keeps it;
another browser or app on the PC needs it as well (**Settings > Connect your tools**).

## Add it to the Home screen

- **iPhone and iPad**: open the address in Safari, tap **Share**, then **Add to Home Screen**. It opens full screen.
  The Home-screen app keeps its own sign-in, so it asks for the PIN once more.
- **Android**: open it in Chrome, tap **⋮**, then **Add to Home screen** (**Install app** over HTTPS).

## Without the page

`--host 0.0.0.0` on the command line (or `"host"` in the config) still works; the page's switch then can't move it
until Mantissa starts without `--host`. The page's choices win over the config's `"host"`.
