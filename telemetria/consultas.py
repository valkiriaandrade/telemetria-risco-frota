"""Roda sql/consultas_duckdb.sql e imprime cada resultado (para quem não tem o CLI do DuckDB)."""
import duckdb

from .config import RAIZ


def main():
    texto = (RAIZ / "sql" / "consultas_duckdb.sql").read_text(encoding="utf-8")
    con = duckdb.connect()
    con.execute(f"SET file_search_path = '{RAIZ.as_posix()}'")
    blocos = [b.strip() for b in texto.split(";") if b.strip() and not b.strip().startswith("-- Rodar")]
    for bloco in blocos:
        linhas = [l for l in bloco.splitlines() if not l.startswith("--")]
        titulo = next((l for l in bloco.splitlines() if l.startswith("-- ")), "")
        if not "".join(linhas).strip():
            continue
        print("\n" + titulo)
        print(con.execute("\n".join(linhas)).df().to_string(index=False))


if __name__ == "__main__":
    main()
