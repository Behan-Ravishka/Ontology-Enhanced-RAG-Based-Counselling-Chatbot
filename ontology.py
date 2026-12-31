"""Load the ontology and answer questions about it with SPARQL."""
import re
from rdflib import Graph
import config

PREFIX = "PREFIX : <http://example.org/counselling#>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"


class Ontology:
    def __init__(self, path=config.ONTOLOGY_FILE):
        self.g = Graph().parse(path, format="turtle")

    def _q(self, query):
        return [tuple(str(v) for v in row) for row in self.g.query(PREFIX + query)]

    def detect(self, text):
        """Return IDs of concerns whose keywords appear as whole words in the text."""
        clean = re.sub(r"['’]", "", text.lower())
        clean = " " + " ".join(re.findall(r"[a-z]+", clean)) + " "
        rows = self._q("SELECT ?c ?k WHERE { ?c :keyword ?k }")
        return sorted({c.split("#")[1] for c, k in rows if f" {k} " in clean})

    def is_crisis(self, concerns):
        return any(self.g.query(PREFIX + f"ASK {{ :{c} a/rdfs:subClassOf* :CrisisConcern }}").askAnswer
                   for c in concerns)

    def knowledge(self, concerns):
        """Titles, related concerns, linked files and referrals for the concerns."""
        out = {"titles": [], "related": [], "files": [], "referrals": []}
        for c in concerns:
            queries = {
                "titles": f"SELECT ?x WHERE {{ :{c} :title ?x }}",
                "related": f"SELECT ?x WHERE {{ :{c} (:relatedTo|^:relatedTo) ?r . ?r :title ?x }}",
                "files": f"SELECT ?x WHERE {{ :{c} :supportedBy ?d . ?d :fileName ?x }}",
                # direct referral, recommended service, or inherited from the class hierarchy
                "referrals": f"""SELECT ?x WHERE {{
                    {{ :{c} :requiresReferral|:recommendsResource ?s }}
                    UNION {{ :{c} a/rdfs:subClassOf* ?cls . ?cls :defaultReferral ?s }}
                    ?s :title ?x }}""",
            }
            for key, query in queries.items():
                for (value,) in self._q(query):
                    if value not in out[key]:
                        out[key].append(value)
        return out

    def areas(self):
        rows = self._q("SELECT ?t WHERE { ?c :keyword ?k ; :title ?t . FILTER NOT EXISTS { ?c a :CrisisConcern } }")
        return sorted({t for (t,) in rows})
