import os, json, uuid, sqlite3, time, asyncio
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from retrieval import records
load_dotenv()
app=FastAPI(title='CivicBrief')
DB=Path(__file__).with_name('cache.db')
class Query(BaseModel):
    name:str=Field(min_length=2,max_length=100)
    state:str=Field(pattern=r'^[A-Z]{2}$')
    cycle:int=Field(ge=2000,le=2100)
    office:str=Field(min_length=2,max_length=100)

def cache(key,value=None):
    with sqlite3.connect(DB) as db:
        db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, stamp REAL, value TEXT)')
        if value is not None:
            db.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?)',(key,time.time(),json.dumps(value)))
        else:
            row=db.execute('SELECT stamp,value FROM cache WHERE key=?',(key,)).fetchone()
            if row and time.time()-row[0]<3600:return json.loads(row[1])

@app.post('/api/research')
async def research(q:Query):
    key=q.model_dump_json()
    hit=cache(key)
    if hit:return {**hit,'cached':True}
    official=await records(q.name,q.state,q.cycle)
    result={'candidate':q.model_dump(),'records':official,'report':None,'notice':'Records are possible matches, not verified ballot eligibility.'}
    if os.getenv('GOOGLE_API_KEY'):
        from agents import build
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types
        service=InMemorySessionService(); sid=str(uuid.uuid4())
        await service.create_session(app_name='civic',user_id='local',session_id=sid,state={'candidate':key,'official':json.dumps(official)[:40000]})
        runner=Runner(agent=build(),app_name='civic',session_service=service)
        async def run():
            async for event in runner.run_async(user_id='local',session_id=sid,new_message=types.Content(role='user',parts=[types.Part(text='Research the specified candidate.')])):pass
        try:
            await asyncio.wait_for(run(),180)
            session=await service.get_session(app_name='civic',user_id='local',session_id=sid)
            result['report']=session.state.get('report')
        except Exception:
            result['notice']+=' AI research failed; check model configuration and quotas.'
    else:result['notice']+=' Gemini key not configured; showing retrieval results only.'
    if result['report']:cache(key,result)
    return result

class Translation(BaseModel):
    text:str=Field(max_length=30000)
    language:str=Field(pattern=r'^[a-z]{2}(-[A-Z]{2})?$')
@app.post('/api/translate')
async def translate(q:Translation):
    from google.cloud import translate_v3
    project=os.getenv('GOOGLE_CLOUD_PROJECT')
    if not project:raise HTTPException(503,'Translation not configured')
    def run():
        c=translate_v3.TranslationServiceClient()
        return c.translate_text(request={'parent':f'projects/{project}/locations/global','contents':[q.text],'mime_type':'text/plain','target_language_code':q.language,'source_language_code':'en'}).translations[0].translated_text
    try:return {'text':await asyncio.to_thread(run)}
    except Exception:raise HTTPException(503,'Translation unavailable')
class BallotQuery(BaseModel):
    address:str=Field(min_length=8,max_length=300)
    election_id:str|None=None

@app.post('/api/ballot')
async def ballot(q:BallotQuery):
    import httpx
    key=os.getenv('CIVIC_API_KEY')
    result={'contests':[], 'election':{}, 'official_url':'https://www.usa.gov/state-election-office', 'notice':'Ballot coverage unavailable. Check your official election office.'}
    if not key:return result
    params={'key':key,'address':q.address}
    if q.election_id:params['electionId']=q.election_id
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r=await client.get('https://www.googleapis.com/civicinfo/v2/voterinfo',params=params)
            r.raise_for_status(); data=r.json()
        result.update(contests=data.get('contests',[]),election=data.get('election',{}),notice='Provider ballot information may be incomplete; confirm with your official election office. This does not verify registration or eligibility.')
    except (httpx.HTTPError,ValueError):pass
    return result

class Comparison(BaseModel):
    left:Query
    right:Query

@app.post('/api/compare')
async def compare(q:Comparison):
    if (q.left.state,q.left.office.casefold().strip(),q.left.cycle)!=(q.right.state,q.right.office.casefold().strip(),q.right.cycle):
        raise HTTPException(400,'Select candidates for the same contest.')
    if q.left.name.casefold().strip()==q.right.name.casefold().strip():raise HTTPException(400,'Select two distinct candidates.')
    a,b=await asyncio.gather(research(q.left),research(q.right))
    return {'left':a,'right':b}

app.mount('/',StaticFiles(directory=Path(__file__).with_name('static'),html=True),name='static')
