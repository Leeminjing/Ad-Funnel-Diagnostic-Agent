import asyncio

import uvicorn

if __name__ == "__main__":
    server = uvicorn.Server(uvicorn.Config("ad_funnel.composition:app"))
    asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
