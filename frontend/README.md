# Energy & Safety dashboard

From this directory run `npm install` once, then `npm run dev`. Open
http://localhost:5173 with FastAPI running on port 8001. Run `npm run build`
for the TypeScript check and Vite production build.

[Local setup and demo walkthrough](../README.md#run-locally) covers the two
terminals, demo fixtures and optional chat credentials. Keep credentials on
the backend. A single analysis request returns the Predictive Assessment and,
for verified demos, separate Sensor Diagnostic Evidence. Manual analysis
keeps the original display. Diagnostics are live only.

Decision support only. `autonomous_action_allowed = False`.
Consequential actions require authorized human review.
