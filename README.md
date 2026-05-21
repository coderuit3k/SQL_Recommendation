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