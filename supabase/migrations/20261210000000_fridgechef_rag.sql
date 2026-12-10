-- FridgeChef RAG: pgvector knowledge store for the AI Assistant
create extension if not exists vector;

create table if not exists public.fc_documents (
  id           text primary key,              -- "<client_id>:<doc key>"
  client_id    text not null,                 -- anonymous browser id from the website
  doc_key      text not null,
  doc_type     text not null,                 -- recipe | fridge_item | fridge_summary | preferences
  content      text not null,
  content_hash text not null,
  metadata     jsonb not null default '{}'::jsonb,
  embedding    vector(768) not null,
  updated_at   timestamptz not null default now()
);

create index if not exists fc_documents_client_idx on public.fc_documents (client_id);
create index if not exists fc_documents_embedding_idx
  on public.fc_documents using hnsw (embedding vector_cosine_ops);

-- Only the edge function (service role) reads/writes this table.
alter table public.fc_documents enable row level security;

create or replace function public.match_fc_documents(
  query_embedding vector(768),
  p_client_id text,
  match_count int default 8
)
returns table (id text, doc_type text, content text, metadata jsonb, similarity float)
language sql stable
set search_path = public
as $$
  select d.id, d.doc_type, d.content, d.metadata,
         1 - (d.embedding <=> query_embedding) as similarity
  from public.fc_documents d
  where d.client_id = p_client_id
  order by d.embedding <=> query_embedding
  limit match_count;
$$;

revoke all on function public.match_fc_documents(vector, text, int) from public, anon, authenticated;
grant execute on function public.match_fc_documents(vector, text, int) to service_role;
