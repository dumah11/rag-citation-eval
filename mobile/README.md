# Tenancy Law Helper (mobile app)

React Native (Expo, TypeScript) client for the RAG service in `../service/`.

- Chat-style Q&A over the Residential Tenancies Act 2004
- Citations in each answer are tappable and open the full text of that section (`GET /sections/{id}`)
- Refusals ("not covered by the Act") are shown as such, not as answers
- Answers flagged by the service's live checks show a warning, e.g. "Cites a section it wasn't given"
- 👍/👎 feedback is sent to `POST /feedback` and appears on the monitoring dashboard
- Settings: server address (with a connection test) and model (server default, gpt-oss-20b, Llama 3.2)
- Network, timeout and rate-limit (429) errors are shown in plain language

## Run it on your phone

1. Start the API on your laptop, listening on the local network (not just localhost):

   ```bash
   set RAG_RETRIEVER=hybrid                 # needs Ollama + nomic-embed-text; finds s.19B etc.
   python -m uvicorn service.app:create_app --factory --host 0.0.0.0 --port 8000
   ```

   Find the laptop's address with `ipconfig` (Windows, "IPv4 Address") and allow Python through
   the firewall when Windows asks.

2. Install and start the app (Node 22+):

   ```bash
   cd mobile
   npm install
   copy .env.local.example .env.local      # then set EXPO_PUBLIC_API_URL to http://<laptop-ip>:8000
   npx expo start
   ```

   If the project is inside OneDrive, copy `mobile/` (without `node_modules`) to a folder outside
   it first, e.g. `C:\dev\tenancy-mobile`: OneDrive's online-only placeholders break Metro with
   `EINVAL: invalid argument, readlink`.

3. Install **Expo Go** on your phone, connect to the same Wi-Fi as the laptop, and scan the QR code.
   The server address can also be changed in the app's settings (⚙︎).

## Checks

```bash
npm run typecheck     # TypeScript, strict mode
npm test              # citation-parsing self-test
```
