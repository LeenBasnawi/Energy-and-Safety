# Energy & Safety Frontend

React + TypeScript + Vite frontend for the **AI-Powered Predictive Maintenance & OT Incident Analyst Agent**.

The frontend provides:

- Sensor-data analysis form
- Risk result display
- LOW / MEDIUM / HIGH risk indicators
- Incident history
- Human-review acknowledgement
- JSON / Markdown incident export
- Demo scenarios
- Conversational AI Incident Analyst interface connected to the FastAPI backend

## Development

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

The frontend runs at:

```text
http://localhost:5173
```

The Vite development proxy forwards `/api/*` requests to:

```text
http://localhost:8001
```

The FastAPI backend must be running separately.

## Production Build

Validate the production build with:

```bash
npm run build
```

The final hackathon submission was validated successfully with no TypeScript build errors.