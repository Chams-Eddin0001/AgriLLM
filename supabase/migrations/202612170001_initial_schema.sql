-- AgriLLM Standalone Web App — Initial Supabase Schema & RLS
-- Separate from AgriConnect. Never share users or projects.

create extension if not exists "pgcrypto";

-- 1. Profiles (1:1 with auth.users)
create table if not exists public.profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    display_name text not null default '',
    language text not null default 'ar' check (language in ('ar', 'fr', 'en')),
    governorate text,
    memory_enabled boolean not null default true,
    consent_version text not null default 'v1',
    consent_at timestamptz not null default now(),
    created_at timestamptz not null default now()
);

-- 2. Admin users (written ONLY via service-role or migrations; never user_metadata)
create table if not exists public.admin_users (
    user_id uuid primary key references auth.users(id) on delete cascade,
    created_at timestamptz not null default now()
);

-- 3. Conversations
create table if not exists public.conversations (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    title text not null default 'New chat',
    lang text not null default 'ar' check (lang in ('ar', 'tn', 'fr', 'en')),
    pinned boolean not null default false,
    rolling_summary text not null default '',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_conv_user_updated on public.conversations(user_id, pinned desc, updated_at desc);

-- 4. Messages
create table if not exists public.messages (
    id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references public.conversations(id) on delete cascade,
    user_id uuid not null references auth.users(id) on delete cascade,
    role text not null check (role in ('user', 'assistant', 'system')),
    content text not null,
    citations jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);
create index if not exists idx_msg_conv_created on public.messages(conversation_id, created_at asc);

-- 5. Attachments (metadata only; files live in private storage bucket user-uploads)
create table if not exists public.attachments (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    conversation_id uuid references public.conversations(id) on delete set null,
    storage_path text not null,
    kind text not null check (kind in ('photo', 'pdf', 'docx')),
    size integer not null check (size > 0 and size <= 10485760),
    sha256 text not null,
    status text not null default 'clean' check (status in ('clean', 'rejected', 'pending')),
    created_at timestamptz not null default now()
);
create index if not exists idx_att_user on public.attachments(user_id, created_at desc);

-- 6. Memory items
create table if not exists public.memory_items (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    category text not null default 'notes',
    key text not null,
    value text not null,
    source text not null default 'user_confirmed',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (user_id, category, key)
);
create index if not exists idx_mem_user on public.memory_items(user_id);

-- 7. Feedback
create table if not exists public.feedback (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    conversation_id uuid references public.conversations(id) on delete cascade,
    message_id text not null,
    rating smallint not null check (rating in (-1, 1)),
    comment text not null default '',
    created_at timestamptz not null default now()
);
create index if not exists idx_feedback_user on public.feedback(user_id, created_at desc);

-- 8. Vision submissions (opt-in consented samples for continuous improvement)
create table if not exists public.vision_submissions (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    image_path text not null,
    model_version text not null,
    predicted_label text,
    confidence real not null default 0.0,
    user_label text,
    consent_to_train boolean not null default false,
    review_status text not null default 'pending' check (review_status in ('pending', 'verified', 'rejected')),
    reviewed_by uuid references auth.users(id) on delete set null,
    created_at timestamptz not null default now()
);
create index if not exists idx_vision_review on public.vision_submissions(review_status, confidence asc, created_at desc);

-- 9. Audit log (security events only; NO PII, NO message content)
create table if not exists public.audit_log (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references auth.users(id) on delete set null,
    event_type text not null,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);
create index if not exists idx_audit_created on public.audit_log(created_at desc);

-- =====================================================================
-- Row Level Security (RLS): enabled on EVERY table; no policy = no access
-- =====================================================================
alter table public.profiles enable row level security;
alter table public.admin_users enable row level security;
alter table public.conversations enable row level security;
alter table public.messages enable row level security;
alter table public.attachments enable row level security;
alter table public.memory_items enable row level security;
alter table public.feedback enable row level security;
alter table public.vision_submissions enable row level security;
alter table public.audit_log enable row level security;

-- Helper function to check admin membership without exposing admin_users
create or replace function public.is_admin(uid uuid)
returns boolean
language sql
security definer
stable
as $$
    select exists (select 1 from public.admin_users where user_id = uid);
$$;

-- Profiles: owner-only
create policy "profiles_select_own" on public.profiles for select using (auth.uid() = id);
create policy "profiles_insert_own" on public.profiles for insert with check (auth.uid() = id);
create policy "profiles_update_own" on public.profiles for update using (auth.uid() = id) with check (auth.uid() = id);
create policy "profiles_delete_own" on public.profiles for delete using (auth.uid() = id);

-- Admin users: read-only for self (service-role writes only)
create policy "admin_users_select_self" on public.admin_users for select using (auth.uid() = user_id);

-- Conversations: owner-only
create policy "conversations_owner_all" on public.conversations
    for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Messages: owner-only
create policy "messages_owner_all" on public.messages
    for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Attachments: owner-only
create policy "attachments_owner_all" on public.attachments
    for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Memory items: owner-only
create policy "memory_owner_all" on public.memory_items
    for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Feedback: owner-only
create policy "feedback_owner_all" on public.feedback
    for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Vision submissions: owner can insert/select/delete own; admins can select/update review status
create policy "vision_owner_select" on public.vision_submissions
    for select using (auth.uid() = user_id or public.is_admin(auth.uid()));
create policy "vision_owner_insert" on public.vision_submissions
    for insert with check (auth.uid() = user_id);
create policy "vision_owner_delete" on public.vision_submissions
    for delete using (auth.uid() = user_id);
create policy "vision_admin_update" on public.vision_submissions
    for update using (public.is_admin(auth.uid())) with check (public.is_admin(auth.uid()));

-- Audit log: admins can read; service role writes (no client write policy)
create policy "audit_admin_select" on public.audit_log
    for select using (public.is_admin(auth.uid()));

-- =====================================================================
-- Private Storage Buckets & storage.objects RLS
-- =====================================================================
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
    'user-uploads',
    'user-uploads',
    false,
    10485760,
    array['image/jpeg', 'image/png', 'image/webp', 'application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document']
)
on conflict (id) do update set
    public = false,
    file_size_limit = 10485760,
    allowed_mime_types = excluded.allowed_mime_types;

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
    'vision-training',
    'vision-training',
    false,
    8388608,
    array['image/jpeg', 'image/png', 'image/webp']
)
on conflict (id) do update set
    public = false,
    file_size_limit = 8388608,
    allowed_mime_types = excluded.allowed_mime_types;

-- Storage RLS for user-uploads: {auth.uid()}/...
create policy "user_uploads_select_own" on storage.objects
    for select using (bucket_id = 'user-uploads' and auth.uid()::text = (storage.foldername(name))[1]);
create policy "user_uploads_insert_own" on storage.objects
    for insert with check (bucket_id = 'user-uploads' and auth.uid()::text = (storage.foldername(name))[1]);
create policy "user_uploads_delete_own" on storage.objects
    for delete using (bucket_id = 'user-uploads' and auth.uid()::text = (storage.foldername(name))[1]);

-- Storage RLS for vision-training: admin-only
create policy "vision_training_admin_all" on storage.objects
    for all using (bucket_id = 'vision-training' and public.is_admin(auth.uid()))
    with check (bucket_id = 'vision-training' and public.is_admin(auth.uid()));
