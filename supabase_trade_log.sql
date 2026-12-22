create table if not exists public.trademind_trade_log (
    trade_key text primary key,
    payload jsonb not null,
    updated_at timestamptz not null default now()
);

create or replace function public.trademind_touch_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_trademind_trade_log_updated_at on public.trademind_trade_log;
create trigger trg_trademind_trade_log_updated_at
before update on public.trademind_trade_log
for each row execute function public.trademind_touch_updated_at();

alter table public.trademind_trade_log enable row level security;

-- The app uses the Supabase service-role key from Streamlit Secrets.
-- Never place that key in app.py or commit it to GitHub.
