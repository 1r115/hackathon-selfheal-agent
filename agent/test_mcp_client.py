"""One-off script proving the MCP server works with a real MCP client, not
just that it starts. Not part of the demo - a verification script."""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")


async def main():
    params = StdioServerParameters(command=sys.executable, args=[SERVER_PATH])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Tools discovered by a real MCP client:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description[:70]}...")

            print("\nCalling diagnose_gpu_failure over the protocol...")
            result = await session.call_tool(
                "diagnose_gpu_failure",
                {"log_text": "RuntimeError: CUDA out of memory. Tried to allocate 26.00 GiB."},
            )
            print("Result:", result.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
