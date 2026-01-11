import asyncio
import httpx

async def main():
    base_url = "http://127.0.0.1:8000/api"
    async with httpx.AsyncClient(timeout=90) as client:
        tasks = []
        for i in range(3):
            tasks.append(
                client.post(
                    f"{base_url}/chat",
                    json={"message": f"Compare Kingdee vs Yonyou ERP (run {i})"}
                )
            )

        responses = await asyncio.gather(*tasks)

        for r in responses:
            print("STATUS:", r.status_code)
            print("HEADERS:", r.headers.get("content-type"))
            print("TEXT:", repr(r.text))
            print("-" * 40)

            data = r.json()
            request_id = data.get("request_id")
            if request_id:
                status = await client.get(f"{base_url}/status/{request_id}")
                print("STATUS POLL:", status.json())
                print("-" * 40)

if __name__ == "__main__":
    asyncio.run(main())
