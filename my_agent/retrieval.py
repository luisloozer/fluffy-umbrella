import os, asyncio, httpx

async def fetch(client, source, url, params, key, headers=None):
    if not key:
        return {'source':source,'status':'not configured','url':url}
    try:
        r=await client.get(url,params=params,headers=headers)
        r.raise_for_status()
        return {'source':source,'status':'retrieved','url':url,'data':r.json()}
    except (httpx.HTTPError, ValueError):
        return {'source':source,'status':'retrieval failed','url':url}

async def records(name,state,cycle):
    fec=os.getenv('FEC_API_KEY'); congress=os.getenv('CONGRESS_API_KEY'); states=os.getenv('OPENSTATES_API_KEY')
    async with httpx.AsyncClient(timeout=20) as c:
        return await asyncio.gather(
            fetch(c,'FEC','https://api.open.fec.gov/v1/candidates/search/',{'q':name,'state':state,'cycle':cycle,'api_key':fec,'per_page':10},fec),
            fetch(c,'Congress.gov',f'https://api.congress.gov/v3/member/{state}',{'api_key':congress,'format':'json','limit':250},congress),
            fetch(c,'Open States','https://v3.openstates.org/people',{'name':name,'jurisdiction':state.lower()},states,{'X-API-KEY':states} if states else None))
