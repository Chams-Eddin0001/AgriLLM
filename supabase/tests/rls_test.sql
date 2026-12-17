-- RLS Verification Script for AgriLLM Standalone Supabase Schema
-- Run inside a transaction in Supabase SQL Editor or `psql` and ROLLBACK at the end.

begin;

-- Create two synthetic auth users
insert into auth.users (id, email) values
    ('11111111-1111-1111-1111-111111111111', 'user_a@example.com'),
    ('22222222-2222-2222-2222-222222222222', 'user_b@example.com')
on conflict (id) do nothing;

-- Seed User A rows as service_role
insert into public.profiles (id, display_name, language) values
    ('11111111-1111-1111-1111-111111111111', 'Farmer A', 'ar')
on conflict (id) do nothing;

insert into public.conversations (id, user_id, title) values
    ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', '11111111-1111-1111-1111-111111111111', 'Olive Care')
on conflict (id) do nothing;

insert into public.memory_items (user_id, category, key, value) values
    ('11111111-1111-1111-1111-111111111111', 'governorate', 'governorate', 'Sfax')
on conflict (user_id, category, key) do nothing;

-- Switch to authenticated role as User B
set local role authenticated;
select set_config('request.jwt.claim.sub', '22222222-2222-2222-2222-222222222222', true);

do $$
declare
    cnt int;
begin
    -- 1. User B MUST NOT see User A's profile, conversation, or memory
    select count(*) into cnt from public.profiles where id = '11111111-1111-1111-1111-111111111111';
    if cnt <> 0 then raise exception 'RLS FAIL: User B read User A profile'; end if;

    select count(*) into cnt from public.conversations where id = 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa';
    if cnt <> 0 then raise exception 'RLS FAIL: User B read User A conversation'; end if;

    select count(*) into cnt from public.memory_items where user_id = '11111111-1111-1111-1111-111111111111';
    if cnt <> 0 then raise exception 'RLS FAIL: User B read User A memory'; end if;

    -- 2. User B MUST NOT be able to insert a conversation owned by User A
    begin
        insert into public.conversations (user_id, title) values ('11111111-1111-1111-1111-111111111111', 'Hijack');
        raise exception 'RLS FAIL: User B inserted conversation for User A';
    exception when insufficient_privilege then
        null; -- expected
    end;

    -- 3. User B MUST NOT be able to promote self to admin_users
    begin
        insert into public.admin_users (user_id) values ('22222222-2222-2222-2222-222222222222');
        raise exception 'RLS FAIL: User B inserted into admin_users';
    exception when insufficient_privilege then
        null; -- expected
    end;

    -- 4. User B MUST NOT read audit_log
    select count(*) into cnt from public.audit_log;
    if cnt <> 0 then raise exception 'RLS FAIL: Non-admin read audit_log'; end if;
end $$;

rollback;
