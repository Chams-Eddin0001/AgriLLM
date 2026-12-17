# Supabase Setup Guide (Standalone AgriLLM)

> **Important:** Create a **brand-new** Supabase project for AgriLLM. Do **not** reuse AgriConnect's Supabase project, keys, or users.

## 1. Create the Project
1. Go to [https://supabase.com/dashboard](https://supabase.com/dashboard) and click **New project**.
2. Name it `agrillm-standalone`.
3. Choose the closest region to Tunisia (recommended: **West EU (Frankfurt)** or **West EU (Paris)**).
4. Generate and save a strong database password.

## 2. Apply Database & Storage Migrations
You can apply [202612170001_initial_schema.sql](file:///home/kali/Desktop/projects/AgriLLM/supabase/migrations/202612170001_initial_schema.sql) in either of two ways:
- **Via Supabase Dashboard**: Open **SQL Editor** → paste the contents of `supabase/migrations/202612170001_initial_schema.sql` → click **Run**.
- **Via Supabase CLI**:
  ```bash
  supabase link --project-ref YOUR_PROJECT_REF
  supabase db push
  ```

Verify RLS by running [rls_test.sql](file:///home/kali/Desktop/projects/AgriLLM/supabase/tests/rls_test.sql) in the SQL Editor (it rolls back automatically at the end).

## 3. Configure Environment Variables
Copy `.env.example` to `.env` (and `web/.env.local` if running Next.js directly):
- `NEXT_PUBLIC_SUPABASE_URL` / `SUPABASE_URL`: Project Settings → API → Project URL
- `NEXT_PUBLIC_SUPABASE_ANON_KEY`: Project Settings → API → `anon` `public` key
- `SUPABASE_SERVICE_ROLE_KEY`: Project Settings → API → `service_role` key (**server-only**, never put in `NEXT_PUBLIC_*`)
- `AGRILLM_REQUIRE_SUPABASE_AUTH=1` in production

## 4. Configure Auth, Redirect URLs, SMTP, and CAPTCHA
1. **Email Auth**: Authentication → Providers → Email → enable **Confirm email**. Disable Phone/SMS OTP.
2. **Redirect URLs**: Authentication → URL Configuration:
   - Site URL: `http://127.0.0.1:3000` (or your production domain)
   - Additional Redirect URLs:
     - `http://127.0.0.1:3000/auth/callback`
     - `http://localhost:3000/auth/callback`
     - `http://127.0.0.1:3000/reset-password`
3. **Custom SMTP**: Authentication → SMTP Settings → configure your SMTP provider (Resend, Brevo, or Postmark) so confirmation and password-reset emails are delivered reliably.
4. **CAPTCHA Protection**:
   - Create a Cloudflare Turnstile widget (or hCaptcha) and get the **Site Key** and **Secret Key**.
   - In Supabase Dashboard: Authentication → Bot and Abuse Protection → enable **Turnstile** and paste your **Secret Key**.
   - Put the **Site Key** in `.env` as `NEXT_PUBLIC_TURNSTILE_SITE_KEY`.

## 5. Grant Admin Role (for Vision Review & Audit Log)
Never put roles in `user_metadata`. Promote an admin in SQL Editor using `service_role`:
```sql
insert into public.admin_users (user_id)
values ('YOUR-USER-UUID-HERE')
on conflict do nothing;
```
