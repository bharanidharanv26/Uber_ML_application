# Deploy on Vercel

The project deploys as one Vercel project with two services:

- `frontend/` – React + Vite static site
- `backend/` – FastAPI, loaded as a Python function

Both use the same domain. Requests to `/api/*` go to FastAPI. All other
requests go to the React app.

## 1. Hosted PostgreSQL (required)

The local database (`localhost/uber_ml`) is not reachable from Vercel. Create a
free PostgreSQL database, for example on [Neon](https://neon.tech), and copy
its connection string.

Use the SQLAlchemy format:

```
postgresql+psycopg2://USER:PASSWORD@HOST/DBNAME?sslmode=require
```

The backend creates the `predictions` table and its columns on startup.

## 2. Model file

Vercel Hobby limits source uploads to 100 MB. The original model is 121 MB.

`backend/uber_models_compressed.joblib` is a compressed copy (23.6 MB) of the
same trained models. The backend loads it when it exists and falls back to
`uber_models.joblib`. Recreate it after retraining with:

```bash
cd backend && python make_deploy_model.py
```

## 3. Vercel project

```bash
npx vercel login
npx vercel            # create the project (preview)
npx vercel env add DATABASE_URL production
npx vercel --prod
```

Set these environment variables in the Vercel dashboard for Production,
Preview and Development:

| Name | Value |
| --- | --- |
| `DATABASE_URL` | your hosted PostgreSQL URL |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` (allows bundles up to 5 GB) |

`VERCEL_SUPPORT_LARGE_FUNCTIONS=1` is only needed if the build fails because
the Python function is over the 500 MB limit. New projects usually allow large
functions by default.

Deploy from GitHub instead if you prefer:

1. Commit the project, including `backend/uber_models_compressed.joblib`.
2. Import the repo in Vercel.
3. Add the environment variables above.
4. Deploy.

## Limits to know

- The Python function loads the model on a cold start. The first request after
  idle time is slower.
- Vercel Functions use Fluid compute and stay warm for a while after traffic.
- The free plan has limited function hours and database storage.
