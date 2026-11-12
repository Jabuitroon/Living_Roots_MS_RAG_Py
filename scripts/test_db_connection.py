import asyncio
import os
from urllib.parse import urlparse

import asyncpg
from dotenv import load_dotenv


async def main():
    load_dotenv(override=False)

    dsn = os.getenv("DATABASE_URL")

    if not dsn:
        print("ERROR: DATABASE_URL no está definida.")
        print("Directorio actual:", os.getcwd())
        return

    parsed = urlparse(dsn)

    print("Configuración detectada:")
    print("Host:", parsed.hostname)
    print("Puerto:", parsed.port or 5432)
    print("Usuario:", parsed.username)
    print("Base de datos:", parsed.path.lstrip("/"))
    print("Contraseña configurada:", parsed.password is not None)

    try:
        print("Intentando conectar...")

        conn = await asyncpg.connect(
            dsn=dsn,
            timeout=10,
            ssl=False,
            server_settings={"application_name": "connection_test"},
        )

        try:
            result = await conn.fetchval("SELECT 1")
            print("Conexión exitosa:", result)
        finally:
            await conn.close()

    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())