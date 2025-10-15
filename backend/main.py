from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal
import random
from copy import deepcopy
import math

#EL CATALOGO

DEFAULT_CATALOG = [
{"id": 1, "nombre": "Mini nevera", "area": 0.25, "beneficio": 40, "stock": 5, "costo": 0.0},
{"id": 2, "nombre": "Televisor 32\"", "area": 0.1125, "beneficio": 60, "stock": 6, "costo": 0.0},
{"id": 3, "nombre": "Lavadora", "area": 0.36, "beneficio": 90, "stock": 300, "costo": 0.0},
{"id": 4, "nombre": "Microondas", "area": 0.20, "beneficio": 25, "stock": 8, "costo": 0.0},
{"id": 5, "nombre": "Aire acondicionado", "area": 0.27, "beneficio": 110, "stock": 2, "costo": 0.0},
{"id": 6, "nombre": "Licuadora", "area": 0.04, "beneficio": 8, "stock": 10, "costo": 0.0},
{"id": 7, "nombre": "Nevera grande", "area": 0.6, "beneficio": 220, "stock": 2, "costo": 0.0},
{"id": 8, "nombre": "Horno eléctrico", "area": 0.36, "beneficio": 65, "stock": 3, "costo": 0.0},
{"id": 9, "nombre": "Aspiradora", "area": 0.0875, "beneficio": 28, "stock": 6, "costo": 0.0},
{"id": 10, "nombre": "Plancha", "area": 0.06, "beneficio": 10, "stock": 12, "costo": 0.0},
{"id": 11, "nombre": "Cocina a gas", "area": 0.48, "beneficio": 130, "stock": 2, "costo": 0.0},
{"id": 12, "nombre": "Extractor cocina", "area": 0.18, "beneficio": 45, "stock": 4, "costo": 0.0},
]

AREA_MAXIMA = 50.0
UMBRAL_EFICIENCIA = 100.0

#MODELOS

class Articulo(BaseModel):
    id: int
    nombre: str
    area: float
    beneficio: float
    stock: int
    costo: float = 0.0 # opcional; el GA usa 'beneficio'
    enabled: bool = True

class GAParams(BaseModel):
    poblacion: int = Field(200, ge=10, le=5000)
    generaciones: int = Field(200, ge=1, le=5000)
    pc: float = Field(0.6, ge=0.0, le=1.0)
    pm: float = Field(0.15, ge=0.0, le=1.0)
    torneo_k: int = Field(3, ge=2, le=10)
    seleccion: Literal["torneo", "ruleta"] = "torneo"
    elitismo: bool = True # ON/OFF
    seed: int = 42


class RunRequest(BaseModel):
    articulos: List[Articulo]
    params: GAParams


#APP
app = FastAPI(title="Optimización de Área con GA", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/catalogo")
def get_catalog():
    return {"catalogo": DEFAULT_CATALOG}

#GA helpers

def crear_individuo(cat):
    return [random.randint(0, a["stock"]) for a in cat]


def decodificar(ind, cat):
    area = sum(c*a["area"] for c,a in zip(ind, cat))
    ben = sum(c*a["beneficio"] for c,a in zip(ind, cat))
    return area, ben


def aptitud(ind, cat, penal=1000.0):
   area, ben = decodificar(ind, cat)
   if area > AREA_MAXIMA:
      ben -= penal * (area - AREA_MAXIMA)
   for c,a in zip(ind, cat):
       if c>0:
           eff = a["beneficio"]/a["area"]
           if eff < UMBRAL_EFICIENCIA:
               ben -= (UMBRAL_EFICIENCIA - eff) * c * 0.3
   return ben


def seleccion_torneo(pop, fit, k=3):
    idxs = random.sample(range(len(pop)), k)
    return deepcopy(pop[max(idxs, key=lambda i: fit[i])])


def seleccion_ruleta(pop, fit):
    m = min(fit); shift = -m + 1e-9 if m <= 0 else 0.0
    pesos = [f+shift for f in fit]; total = sum(pesos)
    if total <= 0:
        from copy import deepcopy
        import random as rnd
        return deepcopy(rnd.choice(pop))
    import random as rnd
    r = rnd.random()*total; acc = 0.0
    for ind,w in zip(pop,pesos):
        acc += w
        if acc >= r: return deepcopy(ind)
    return deepcopy(pop[-1])


def cruce_uniforme(p1, p2, pc):
    h1, h2 = p1[:], p2[:]
    for i in range(len(p1)):
        if random.random() < pc:
             h1[i], h2[i] = h2[i], h1[i]
    return h1, h2


def mutar(ind, pm, cat):
    for i in range(len(ind)):
        if random.random() < pm:
             r = random.random()
             if r < 0.45:
                 ind[i] = max(0, ind[i]-1)
             elif r < 0.90:
                  ind[i] = min(cat[i]["stock"], ind[i]+1)
             else:
                  ind[i] = random.randint(0, cat[i]["stock"])
    return ind


def construir_layout(ind, cat, ancho=10.0, alto=5.0):
    x=y=0.0; row_h=0.0; items=[]
    for a,c in zip(cat, ind):
        for _ in range(c):
            lado = math.sqrt(a["area"]) # 1 unidad por cuadrado
            if x+lado > ancho:
                x = 0.0; y += row_h; row_h = 0.0
            if y+lado > alto:
                items.append({"id":a["id"],"nombre":a["nombre"],"x":None,"y":None,"lado":lado});
                continue
            items.append({"id":a["id"],"nombre":a["nombre"],"x":x,"y":y,"lado":lado})
            x += lado; row_h = max(row_h, lado)
    return {"ancho": ancho, "alto": alto, "items": items}


#evolucion

def run_ga(cat, params: GAParams):
    random.seed(params.seed)
    catalogo = [a for a in cat if a["enabled"] and a["stock"]>0]
    if not catalogo:
        return {
            "best": [], "fitness_history": [], "area": 0.0, "beneficio": 0.0, "utilizacion": 0.0,
            "layout": {"ancho":10.0, "alto":5.0, "items": []}, "params": params.dict()
        }


    P=params.poblacion; G=params.generaciones; pc=params.pc; pm=params.pm; elit_count = 2 if params.elitismo else 0
    pop=[crear_individuo(catalogo) for _ in range(P)]
    fit=[aptitud(ind, catalogo) for ind in pop]


    best=None; bestf=-1e18; hist=[]


    for _ in range(G):
        pairs=sorted(zip(pop,fit), key=lambda x:x[1], reverse=True)
        if pairs[0][1] > bestf:
            bestf=pairs[0][1]; best=deepcopy(pairs[0][0])
        hist.append(pairs[0][1])


        nueva=[deepcopy(pairs[i][0]) for i in range(min(elit_count, len(pairs)))]
        while len(nueva) < P:
            if params.seleccion=="ruleta":
                p1=seleccion_ruleta(pop,fit); p2=seleccion_ruleta(pop,fit)
            else:
                p1=seleccion_torneo(pop,fit,params.torneo_k); p2=seleccion_torneo(pop,fit,params.torneo_k)
            if random.random() < pc:
                h1,h2=cruce_uniforme(p1,p2,pc)
            else:
                h1,h2=deepcopy(p1),deepcopy(p2)
            nueva.extend([mutar(h1,pm,catalogo), mutar(h2,pm,catalogo)])
        pop=nueva[:P]; fit=[aptitud(ind, catalogo) for ind in pop]


    area, ben = decodificar(best, catalogo); layout=construir_layout(best, catalogo)
    resumen=[{"id":a["id"],"nombre":a["nombre"],"cantidad":c,"area_unit":a["area"],"beneficio_unit":a["beneficio"],"costo_unit":a.get("costo",0.0)}
             for a,c in zip(catalogo,best) if c>0]


    return {"best":resumen, "fitness_history":hist, "area":area, "beneficio":ben, "utilizacion": area/AREA_MAXIMA, "layout":layout, "params":params.dict()}


@app.post("/run")
def run(req: RunRequest):
    cat = [a.dict() for a in req.articulos]
    return run_ga(cat, req.params)