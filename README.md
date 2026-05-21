# DS2 Recommendation Explorer

DS2 Recommendation Explorer is a friendly movie discovery and analytics app. It combines a modern React frontend with a recommendation/analytics backend so users can ask for suggestions in natural language and get back either:

- recommendation cards for search-style queries
- dataframe/table results for analytic queries
- short explanations that describe why the result was returned

The experience is intentionally designed to feel warm, visual, and easy to understand.

## Highlights

- Clean natural-language search bar
- Recommendation cards with title, category, price, stock, and explanation
- Analytics mode that renders tabular results
- Animated loading skeletons and smooth UI transitions
- Dark mode and a more friendly visual style
- Cached query replay from Supabase for faster repeated queries
- Better saved previews in Supabase so repeated queries can restore useful results

## Example result

The screenshot below shows the updated recommendation experience with richer cards and the refined explanation area.

![Updated recommendation UI](./docs/recommendation-result.jpg)

## How it works

1. The user enters a natural-language query.
2. The backend classifies the query as search or analytic.
3. Search queries return ranked recommendations.
4. Analytic queries return dataframe/table output.
5. Query results are persisted to Supabase so repeated queries can be served faster.
6. When a cached match exists, the app rehydrates the saved result instead of recomputing it.

## What users see

- A natural-language query box
- Returned recommendation cards
- Product title
- Actor
- Category
- Price
- Availability / stock
- Short explanation
- Tags
- Analytics tables when the query is calculation-focused

The UI intentionally hides internal ranking scores and focuses on the result that matters to the user.

## Environment setup

Before running the app, create a local `.env` file in the project root.

1. Copy the example file:

```bash
copy .env.example .env
```

2. Open `.env` and fill in your real values for the required keys:
   - `OPENAI_API_KEY`
   - `OPENAI_MODEL_NAME`
   - `OPENAI_EMBED_MODEL`
   - `COHERE_API_KEY`
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`

3. Keep the optional settings only if you use those services:
   - `QDRANT_URL`
   - `QDRANT_API_KEY`

4. Leave the performance and training settings as-is unless you need to tune model training.

Example `.env` file:

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL_NAME=gpt-4.1-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
COHERE_API_KEY=your-cohere-key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your-qdrant-key
LOW_MEM_MODE=1
ALS_USE_GPU=0
```

## Run locally

Install dependencies:

```bash
npm install
```

Start the backend and frontend together:

```bash
npm run dev:all
```

Or run them separately:

```bash
npm run dev:api
npm run dev
```

## Build

```bash
npm run build
```

## Notes on Supabase caching

This project stores query runs and evaluation logs in Supabase. For repeated queries, the app can reload the saved response instead of running the full pipeline again. This saves time and preserves the recommendation experience.