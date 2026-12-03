#!/usr/bin/env python3
"""Enrich all skull and postcranial bone descriptions in assets/descriptions.json
with comprehensive, 100% original Romanian osteological landmarks (rugosities, crests,
lines, eminences, processes, spines, fossae, grooves, notches), foramina/canals/fissures
(`orificii`), and named sutures/articulations (`articulatii`), synthesized after
Victor Papilian (Anatomia omului, vol. I) and Netter (ed. 3).
"""

from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESC_PATH = ROOT / 'assets/descriptions.json'
MC_PATH = ROOT / 'assets/catalog.json'
FC_PATH = ROOT / 'assets/female/catalog.json'

# Canonical osteology dictionary keyed by base slug
BONE_DATA = {
    # ───────────────────────── NEUROCRANIU ─────────────────────────
    'frontal-bone': {
        'text': (
            'Osul frontal (Os frontale) este un os nepereche, median și simetric al neurocraniului, pneumatizat prin cele '
            'două sinusuri frontale. Alcătuiește regiunea frunții și partea anterioară a calvariei prin solzul său vertical, '
            'precum și cea mai mare parte a tavanului orbitelor și a etajului anterior al bazei craniului prin porțiunea sa '
            'orizontală (orbito-nazală).'
        ),
        'details': {
            'localizare': 'Partea anterosuperioară a craniului, deasupra masivului facial, înaintea oaselor parietale și a sfenoidului',
            'repere': (
                'solzul frontal, eminențele (tuberozitățile) frontale, arcadele supraciliare (sprâncenoase), glabela, '
                'restul suturii frontale (metopice), marginea supraorbitară, procesul zigomatic, linia temporală, '
                'fața temporală, partea nazală, marginea nazală, spina nazală a frontalului, părțile orbitale, '
                'fosa glandei lacrimale, foseta trohleară, spina trohleară, incizura etmoidală, semicelulele frontale, '
                'șanțul etmoidal anterior, șanțul etmoidal posterior, creasta frontală, șanțul sinusului sagital superior, '
                'fosetele granulare (Pacchioni), șanțurile arteriale meningee, impresiunile digitiforme și eminențele mamilare, '
                'sinusurile frontale și septul intersinusal'
            ),
            'orificii': (
                'incizura / gaura supraorbitară (vasele și n. supraorbital), '
                'incizura / gaura frontală (vasele supratrohleare și ramura medială a n. supraorbital), '
                'gaura oarbă — foramen caecum (prelungire durală și v. emisară frontonazală Sperino), '
                'gaura etmoidală anterioară (vasele și n. etmoidal anterior), '
                'gaura etmoidală posterioară (vasele și n. etmoidal posterior), '
                'apertura sinusului frontal și canalul frontonazal (deschis în meatul nazal mijlociu)'
            ),
            'articulatii': (
                'Sutura coronală (cu oasele parietale), sutura frontală / metopică (vestigiu median), '
                'sutura sfenofrontală (cu aripile mici și mari ale sfenoidului), sutura frontozigomatică (cu oasele zigomatice), '
                'sutura frontonazală (cu oasele nazale — nasion), sutura frontomaxilară (cu procesele frontale ale maxilelor), '
                'sutura frontolacrimală (cu oasele lacrimale), sutura frontoetmoidală (cu osul etmoid)'
            ),
            'clinic': (
                'La nou-născut cele două jumătăți sunt despărțite de sutura metopică, iar la întâlnirea cu parietalele se află '
                'fontanela anterioară (bregmatică); fracturile peretelui posterior al sinusului frontal pot deschide dura mater '
                'cu rinolicvoree.'
            ),
        },
        'plates': [2, 4, 6, 7, 9, 11],
    },

    'parietal-bone': {
        'text': (
            'Osul parietal (Os parietale) este un os pereche, patrulater și boltit al calvariei, care formează partea centrală '
            'a tavanului și a pereților laterali ai cutiei craniene. Prezintă două fețe (exocraniană convexă și endocraniană '
            'concavă), patru margini dințate sau teșite în solz și patru unghiuri corespunzătoare marilor repere craniometrice.'
        ),
        'details': {
            'localizare': 'Bolta și peretele superolateral al neurocraniului, între frontal, occipital, temporal și sfenoid',
            'repere': (
                'eminența (tuberozitatea) parietală, linia temporală superioară (inserția fasciei temporale), '
                'linia temporală inferioară (originea m. temporal), fosa parietală endocraniană, '
                'șanțul sinusului sagital superior, fosetele granulare (Pacchioni), '
                'șanțurile arteriale în „frunză de smochin” (ramurile a. meningee medii), '
                'șanțul sinusului sigmoidian (pe unghiul mastoidian), unghiul frontal (bregma), '
                'unghiul sfenoidal (pterion), unghiul occipital (lambda), unghiul mastoidian (asterion), obelionul'
            ),
            'orificii': 'gaura parietală (v. emisară parietală Santorini și ramură meningee din a. occipitală)',
            'articulatii': (
                'Sutura sagitală (cu parietalul opus), sutura coronală (cu frontalul), sutura lambdoidă (cu occipitalul), '
                'sutura scuamoasă și sutura parietomastoidiană (cu temporalul), sutura sfenoparietală (cu aripa mare a sfenoidului)'
            ),
            'clinic': (
                'Unghiul sfenoidal participă la pterion — zonă subțire a cărei fractură secționează ramura anterioară a arterei '
                'meningee medii, generând hematom epidural acut.'
            ),
        },
        'plates': [4, 7, 6, 11, 2],
    },

    'occipital-bone': {
        'text': (
            'Osul occipital (Os occipitale) este un os nepereche și median care închide postero-inferior neurocraniul, '
            'participând atât la bolta craniană (calvaria), cât și la fosa craniană posterioară a bazei craniului. Cele patru '
            'porțiuni ale sale — partea bazilară, cele două părți laterale și solzul occipitalului — sunt dispuse în jurul '
            'găurii occipitale mari, realizând joncțiunea cranio-vertebrală.'
        ),
        'details': {
            'localizare': 'Partea posterioară și posteroinferioară (exobazală și endobazală) a craniului',
            'repere': (
                'partea bazilară, clivusul (șanțul bazilar pt. punte, bulb și a. bazilară), tuberculul faringian (rafeul faringian), '
                'foseta naviculară, șanțul sinusului pietros inferior, părțile laterale, condilii occipitali, fosa condiliană, '
                'tuberculul jugular, procesul jugular, incizura jugulară și procesul intrajugular, solzul occipitalului, '
                'protuberanța occipitală externă (inion), creasta occipitală externă, linia nucală supremă, '
                'linia nucală superioară, linia nucală inferioară, planul occipital și planul nucal, eminența cruciformă, '
                'protuberanța occipitală internă, creasta occipitală internă, șanțul sinusului sagital superior, '
                'șanțul sinusului transvers, șanțul sinusului sigmoidian, fosele cerebrale și fosele cerebeloase'
            ),
            'orificii': (
                'gaura occipitală mare — foramen magnum (joncțiunea bulbomedulară, meningele, aa. vertebrale, aa. spinale și '
                'rădăcinile spinale ale n. accesor XI), canalul hipoglosului (n. hipoglos XII și plex venos), '
                'canalul condilian — inconstant (v. emisară condiliană), gaura jugulară — delimitată cu stânca temporalului '
                '(nn. IX, X, XI, sinusul pietros inferior și v. jugulară internă)'
            ),
            'articulatii': (
                'Sutura lambdoidă (cu oasele parietale), sutura occipitomastoidiană și fisura pietrooccipitală (cu oasele temporale), '
                'sincondroza sfenooccipitală (cu corpul sfenoidului), articulațiile atlanto-occipitale (cu atlasul C1)'
            ),
            'clinic': (
                'Fracturile bazei fosei craniene posterioare pot interesa gaura jugulară (sindromul Vernet — paralizia nervilor IX, '
                'X, XI) sau canalul hipoglosului (devierea limbii de partea leziunii).'
            ),
        },
        'plates': [8, 9, 4, 6, 7, 17],
    },

    'temporal-bone': {
        'text': (
            'Osul temporal (Os temporale) este un os pereche de mare complexitate arhitecturală, situat la partea inferolaterală '
            'a neurocraniului. Reunește solzul (partea scuamoasă), partea mastoidiană pneumatizată, partea timpanică și stânca '
            'temporalului (partea pietroasă), adăpostind în profunzimea stâncii organul vestibulocohlear, cavitatea timpanică cu '
            'cele trei oscioare ale auzului, canalul carotic și canalul nervului facial.'
        ),
        'details': {
            'localizare': 'Peretele lateral și baza craniului (fosele craniene mijlocie și posterioară), între sfenoid, parietal și occipital',
            'repere': (
                'solzul temporalului, șanțul arterei temporale medii, procesul zigomatic, creasta supramastoidiană, '
                'tuberculul articular, fosa mandibulară (glenoidă), incizura parietală, procesul mastoidian, '
                'incizura mastoidiană (digastrică), șanțul arterei occipitale, triunghiul suprameatic (Chipault) și spina suprameatică (Henle), '
                'șanțul sinusului sigmoidian, antrul și celulele mastoidiene, stânca temporalului (piramida pietroasă), '
                'impresiunea trigeminală (Gasser), eminența arcuată, tegmen tympani, șanțurile nervilor pietroși mare și mic, '
                'șanțul sinusului pietros superior, foseta subarcuată, procesul stiloid și teaca (vagina) procesului stiloid, '
                'fosa jugulară, foseta pietroasă (stâncoasă), partea timpanică și șanțul timpanic'
            ),
            'orificii': (
                'porul și meatul acustic extern, porul și meatul acustic intern (nn. VII, intermediar, VIII și a. labirintică), '
                'canalul facialului Falloppio cu hiatul nervului pietros mare și hiatul nervului pietros mic, '
                'gaura stilomastoidiană (n. facial VII și a. stilomastoidiană), canalul carotic (a. carotidă internă și plexul carotic), '
                'canalul musculotubar (semicanalul m. tensor al timpanului și semicanalul trompei auditive), '
                'fisura pietrotimpanică Glaser (n. coarda timpanului și a. timpanică anterioară), '
                'fisura timpanomastoidiană (r. auriculară a n. vag), canaliculul timpanic Jacobson (n. timpanic din IX), '
                'apertura externă a apeductului vestibulului și a canaliculului cohleei, gaura mastoidiană (v. emisară mastoidiană), '
                'gaura jugulară (cu occipitalul) și gaura ruptă — foramen lacerum (la vârful stâncii)'
            ),
            'articulatii': (
                'Sutura scuamoasă și sutura parietomastoidiană (cu parietalul), sutura occipitomastoidiană (cu occipitalul), '
                'sutura sfenoscuamoasă (cu sfenoidul), sutura temporozigomatică (cu zigomaticul), '
                'articulația temporo-mandibulară (cu mandibula)'
            ),
            'clinic': (
                'Fracturile stâncii temporalului pot produce paralizie facială periferică, hipoacuzie/vertij și otolicvoree; '
                'otita medie supurată se poate propaga prin aditus ad antrum spre celulele mastoidiene (mastoidită).'
            ),
        },
        'plates': [4, 8, 9, 10, 87, 88],
    },

    'sphenoid-bone': {
        'text': (
            'Osul sfenoid (Os sphenoidale) este un os nepereche, median și simetric, așezat ca o pană în centrul bazei craniului, '
            'unde se articulează cu toate oasele neurocraniului și cu o mare parte a viscerocraniului. Este alcătuit din corp '
            '(pneumatizat de sinusul sfenoidal), două aripi mici, două aripi mari și două procese pterigoide.'
        ),
        'details': {
            'localizare': 'Centrul bazei craniului; participă la fosele craniene anterioară și mijlocie, orbite și fosele temporală, infratemporală și pterigopalatină',
            'repere': (
                'corpul sfenoidului, jugul sfenoidal, limbul sfenoidal, șanțul prechiasmatic, șaua turcească (sella turcica), '
                'tuberculul șeii, fosa hipofizară, procesele clinoide mijlocii, lama patrulateră (dorsum sellae) și procesele clinoide posterioare, '
                'șanțul carotic și lingula sfenoidală, creasta sfenoidală anterioară, ciocul (rostrumul) sfenoidului, '
                'cornetele sfenoidale (Bertin), sinusul sfenoidal, aripile mici (apofizele Ingrassia) și procesele clinoide anterioare, '
                'aripile mari (fețele cerebrală, orbitală, temporală, infratemporală și maxilară), creasta infratemporală și tuberculul sfenoidal, '
                'spina sfenoidului (inserția lig. sfenomandibular), procesele pterigoide (lama medială cu cârligul pterigoidian — hamulus, '
                'fosa scafoidă, lama laterală, fosa pterigoidă, incizura pterigoidă și procesul vaginal)'
            ),
            'orificii': (
                'canalul optic (n. optic II și a. oftalmică), '
                'fisura orbitală superioară (nn. III, IV, VI, ramurile n. oftalmic V1 și v. oftalmică superioară), '
                'gaura rotundă — foramen rotundum (n. maxilar V2), '
                'gaura ovală — foramen ovale (n. mandibular V3 și a. meningee accesorie), '
                'gaura spinoasă — foramen spinosum (vasele meningee medii și r. meningee din V3), '
                'canalul pterigoidian Vidian (n. și vasele canalului pterigoidian), '
                'canalele palatovaginal și vomerovaginal, apertura sinusului sfenoidal, '
                'gaura venoasă Vesalius și gaura pietroasă Arnold (inconstante)'
            ),
            'articulatii': (
                'Sutura sfenofrontală (cu frontalul), sutura sfenoparietală (cu parietalul — pterion), '
                'sutura sfenoscuamoasă (cu temporalul), sutura sfenozigomatică (cu zigomaticul), '
                'schindileza sfenovomeriană (cu vomerul), sincondroza sfenooccipitală (cu occipitalul), etmoidul și oasele palatine'
            ),
            'clinic': (
                'Fosa hipofizară poate fi abordată neurochirurgical transnazal-transsfenoidal prin sinusul sfenoidal; '
                'raportul intim cu sinusul cavernos explică afectarea nervilor III, IV, V1, V2 și VI în patologia selară.'
            ),
        },
        'plates': [9, 8, 10, 4, 2, 6],
    },

    'ethmoid-bone': {
        'text': (
            'Osul etmoid (Os ethmoidale) este un os nepereche, median și pneumatic, încastrat în incizura etmoidală a osului '
            'frontal. Alcătuit dintr-o lamă orizontală ciuruită, o lamă verticală mediană și două labirinturi laterale bogate în '
            'celule aerice, etmoidul separă fosa craniană anterioară de fosele nazale și formează cea mai mare parte a peretelui '
            'medial al orbitelor.'
        ),
        'details': {
            'localizare': 'Partea anteromediană a bazei craniului, între cele două orbite și la plafonul cavității nazale',
            'repere': (
                'lama ciuruită (orizontală), crista galli (inserția coasei creierului) și aripile cristei galli, '
                'lama perpendiculară (septul nazal osos anterosuperior), labirinturile etmoidale (masele laterale), '
                'celulele etmoidale anterioare, mijlocii și posterioare, lama orbitală (lamina papyracea), '
                'cornetul nazal suprem (Santorini — inconstant), cornetul nazal superior, cornetul nazal mijlociu, '
                'meatul nazal superior, bula etmoidală, procesul uncinat, hiatul semilunar și infundibulul etmoidal'
            ),
            'orificii': (
                'orificiile lamei ciuruite (filetele nervilor olfactivi I), fanta etmoidală și gaura etmoidală anterioară '
                '(vasele și n. etmoidal anterior), gaura etmoidală posterioară (vasele și n. etmoidal posterior), '
                'orificiile celulelor etmoidale (în meaturile nazale mijlociu și superior)'
            ),
            'articulatii': (
                'Sutura frontoetmoidală (cu osul frontal), corpul sfenoidului, oasele nazale, maxilele, oasele lacrimale, '
                'oasele palatine, vomerul și cornetele nazale inferioare'
            ),
            'clinic': (
                'Fractura lamei ciuruite determină anosmie și rinolicvoree; subțirimea lamei papyracea favorizează propagarea '
                'etmoiditelor acute spre țesutul celulo-adipos al orbitei.'
            ),
        },
        'plates': [9, 33, 35, 2, 6, 46],
    },

    # ───────────────────────── VISCEROCRANIU & HIOID ─────────────────────────
    'maxilla': {
        'text': (
            'Maxila sau osul maxilar (Maxilla) este osul pereche central și fix al viscerocraniului. Cele două maxile unite '
            'alcătuiesc fălcile superioare, adăpostesc sinusul maxilar (cel mai voluminos sinus paranazal), poartă arcada dentară '
            'superioară și intră în alcătuirea planșeului orbitei, a peretelui lateral și planșeului foselor nazale, a bolții '
            'palatine și a foselor infratemporală și pterigopalatină.'
        ),
        'details': {
            'localizare': 'Etajul mijlociu al feței, inferior de orbită și lateral de apertura piriformă a nasului',
            'repere': (
                'corpul maxilei, jugăle alveolare, eminența canină, foseta incisivă (mirtiformă), fosa canină, '
                'incizura nazală, spina nazală anterioară, fața orbitală și marginea infraorbitală, șanțul infraorbital, '
                'fața infratemporală și tuberozitatea maxilei, șanțul palatin mare, fața nazală cu creasta concală și șanțul lacrimal, '
                'sinusul maxilar (antrul lui Highmore), procesul frontal cu creasta lacrimală anterioară și creasta etmoidală, '
                'procesul zigomatic și creasta zigomatico-alveolară, procesul alveolar cu alveolele dentare și septurile interalveolare, '
                'procesul palatin cu creasta nazală, spinele palatine și șanțurile palatine'
            ),
            'orificii': (
                'șanțul, canalul și gaura infraorbitală (vasele și n. infraorbital), '
                'orificiile și canalele alveolare supero-posterioare (pe tuberozitatea maxilei, pt. molari), '
                'canalul incisiv și fosa incisivă (n. nazopalatin și vasele incisive/sfenopalatine), '
                'hiatul maxilar (comunicarea sinusului maxilar cu meatul nazal mijlociu), '
                'canalul nazolacrimal (delimitat cu lacrimalul și cornetul inferior), '
                'fisura orbitală inferioară (delimitată cu aripa mare a sfenoidului)'
            ),
            'articulatii': (
                'Sutura intermaxilară și sutura palatină mediană (cu maxila opusă), sutura frontomaxilară (cu frontalul), '
                'sutura zigomaticomaxilară (cu zigomaticul), sutura nazomaxilară (cu nazalul), '
                'sutura lacrimomaxilară (cu lacrimalul), sutura palatină transversă (cu palatinul), '
                'etmoidul, vomerul și cornetul nazal inferior; dinții superiori prin gomfoze'
            ),
            'clinic': (
                'Raportul strâns al rădăcinilor premolarilor și molarilor superiori cu planșeul sinusului maxilar explică sinuzitele '
                'maxilare odontogene; liniile clasice de fractură medio-facială Le Fort I, II și III străbat stâlpii de rezistență ai maxilei.'
            ),
        },
        'plates': [2, 4, 8, 33, 43, 52],
    },

    'mandible': {
        'text': (
            'Mandibula sau maxilarul inferior (Mandibula) este un os nepereche, median și singurul os mobil al scheletului '
            'craniofacial. Alcătuită dintr-un corp orizontal în potcoavă (purtătorul arcadei dentare inferioare) și două ramuri '
            'ascendente patrulatere, mandibula oferă suprafețe rugoase puternice pentru inserția tuturor mușchilor masticatori '
            'și a mușchilor suprahioidieni.'
        ),
        'details': {
            'localizare': 'Etajul inferior al viscerocraniului, articulată mobil la baza craniului cu oasele temporale',
            'repere': (
                'corpul mandibulei, simfiza mentonieră, protuberanța mentonieră (bărbia), tuberculii mentonieri, '
                'foseta incisivă, linia oblică (externă), partea alveolară cu arcul alveolar, jugăle alveolare și trigonul retromolar, '
                'spinele mentoniere — apofizele geni superioare și inferioare, fosa digastrică, linia milohioidiană, '
                'foseta sublinguală (supramilohioidiană), foseta submandibulară (submilohioidiană), șanțul milohioidian, '
                'ramura mandibulei, unghiul mandibulei (gonion), tuberozitatea maseterină (lateral pe unghi), '
                'tuberozitatea pterigoidiană (medial pe unghi), lingula mandibulei — spina lui Spix (inserția lig. sfenomandibular), '
                'procesul coronoid și creasta temporală (inserția m. temporal), incizura mandibulei (sigmoidă), '
                'procesul condilian cu capul mandibulei, colul mandibulei și foseta pterigoidiană (inserția m. pterigoidian lateral)'
            ),
            'orificii': (
                'gaura mandibulară (pe fața medială a ramurii, pt. vasele și n. alveolar inferior), '
                'canalul mandibular (străbate ramura și corpul pe sub alveole), '
                'gaura mentonieră (în dreptul premolarului II inferior, pt. mănunchiul vasculo-nervos mentonier)'
            ),
            'articulatii': 'Articulațiile temporo-mandibulare (bicondiliene cu disc articular); dinții inferiori prin gomfoze',
            'clinic': (
                'Lingula mandibulei (spina Spix) este reperul palpator intraoral pentru anestezia tronculară a nervului alveolar '
                'inferior; datorită formei în arc, fracturile mandibulei sunt adesea duble (de ex. col condilian și unghi/parasimfizar).'
            ),
        },
        'plates': [13, 4, 2, 12, 14],
    },

    'zygomatic-bone': {
        'text': (
            'Osul zigomatic sau malar (Os zygomaticum) este un os pereche, patrulater și compact, care formează relieful pomeților '
            'și leagă masivul maxilar de frontal, temporal și sfenoid. Participă la alcătuirea peretelui lateral și a planșeului '
            'orbitei, a foselor temporală și infratemporală și a arcadei zigomatice.'
        ),
        'details': {
            'localizare': 'Regiunea superolaterală a feței (pometul), inferolateral de cavitatea orbitală',
            'repere': (
                'fața laterală (malară, convexă, inserția mm. zigomatici mare și mic), fața temporală (concavă), '
                'fața orbitală, marginea infraorbitală, procesul frontal, tuberculul orbital (Whitnall — inserția lig. palpebral lateral), '
                'tuberculul marginal, procesul temporal (jumătatea anterioară a arcadei zigomatice), suprafața rugoasă maxilară'
            ),
            'orificii': (
                'gaura zigomatico-orbitală (pe fața orbitală, intrarea n. zigomatic în canalul în „Y”), '
                'gaura zigomaticofacială (pe fața laterală, pt. r. zigomaticofacială din V2), '
                'gaura zigomaticotemporală (pe fața temporală, pt. r. zigomaticotemporală din V2)'
            ),
            'articulatii': (
                'Sutura frontozigomatică (cu frontalul), sutura temporozigomatică (cu temporalul), '
                'sutura zigomaticomaxilară (cu maxila), sutura sfenozigomatică (cu aripa mare a sfenoidului)'
            ),
            'clinic': (
                'Fracturile în „tripod/tetrapod” ale osului zigomatic dezinseră cele patru suturi ale sale, coboară pometul și pot '
                'bloca procesul coronoid al mandibulei sau afecta nervul infraorbital.'
            ),
        },
        'plates': [2, 4, 8, 11, 77],
    },

    'palatine-bone': {
        'text': (
            'Osul palatin (Os palatinum) este un os pereche subțire în formă de „L”, așezat între maxilă și procesul pterigoid al '
            'sfenoidului. Lama sa orizontală completează pătrimea posterioară a palatului dur, iar lama perpendiculară intră în '
            'constituția peretelui lateral al foselor nazale, a fosei pterigopalatine și a vârfului posterior al planșeului orbitei.'
        ),
        'details': {
            'localizare': 'Partea posterioară a cavității nazale și a bolții palatine, înaintea procesului pterigoid',
            'repere': (
                'lama orizontală, creasta palatină (pe fața bucală), creasta nazală, spina nazală posterioară (inserția m. uvulei), '
                'lama perpendiculară, creasta concală (pt. cornetul nazal inferior), creasta etmoidală (pt. cornetul nazal mijlociu), '
                'șanțul palatin mare, procesul piramidal (încastrat în incizura pterigoidă), procesul orbital, procesul sfenoidal'
            ),
            'orificii': (
                'incizura și gaura sfenopalatină (vasele sfenopalatine și nn. nazali posteriori superiori spre cavitatea nazală), '
                'canalul și gaura palatină mare (n. și vasele palatine mari spre palatul dur), '
                'canalele și găurile palatine mici (în procesul piramidal, pt. nn. și vasele palatine mici spre vălul palatin)'
            ),
            'articulatii': (
                'Sutura palatină mediană (cu palatinul opus), sutura palatină transversă (cu procesul palatin al maxilei), '
                'sfenoidul, etmoidul, vomerul și cornetul nazal inferior'
            ),
        },
        'plates': [8, 34, 6, 43, 12],
    },

    'nasal-bone': {
        'text': (
            'Osul nazal (Os nasale) este un os pereche, mic, patrulater și alungit, mai gros și îngust superior și subțire inferior. '
            'Cele două oase nazale se unesc pe linia mediană ca un acoperiș în două ape, formând scheletul osos al rădăcinii și '
            'dosului piramidei nazale.'
        ),
        'details': {
            'localizare': 'Partea superomediană a feței, între procesele frontale ale celor două maxile și sub partea nazală a frontalului',
            'repere': (
                'fața externă convexă transversal (acoperită de mm. procerus și nazal), fața internă (nazală) concavă, '
                'șanțul etmoidal longitudinal (pentru nervul etmoidal anterior), marginea superioară dințată (nasion), '
                'marginea inferioară liberă crenelată (delimitează superior apertura piriformă), creasta internazală posterioară'
            ),
            'orificii': 'gaura nazală / orificiile vasculare nazale (vene emisare mici și ramura nazală externă a n. etmoidal anterior)',
            'articulatii': (
                'Sutura frontonazală (cu frontalul — nasion), sutura internazală (cu osul nazal opus), '
                'sutura nazomaxilară (cu procesul frontal al maxilei), lama perpendiculară a etmoidului și spina nazală a frontalului'
            ),
            'clinic': 'Datorită poziției proeminente, oasele nazale sunt cele mai frecvent fracturate oase ale viscerocraniului.',
        },
        'plates': [2, 4, 32, 35, 6],
    },

    'lacrimal-bone': {
        'text': (
            'Osul lacrimal sau unguis (Os lacrimale) este cel mai mic și mai subțire os al masivului facial, o lamă patrulateră '
            'situată în partea anterioară a peretelui medial al orbitei, între procesul frontal al maxilei și lama orbitală a etmoidului.'
        ),
        'details': {
            'localizare': 'Partea anteromedială a orbitei, lateral de fosele nazale',
            'repere': (
                'fața laterală (orbitală), creasta lacrimală posterioară (originea porțiunii lacrimale Horner a m. orbicular al ochiului), '
                'șanțul lacrimal, fosa sacului lacrimal (împreună cu procesul frontal al maxilei), '
                'cârligul lacrimal (hamulus lacrimalis), fața medială (nazală, acoperă celulele etmoidale anterioare)'
            ),
            'orificii': 'participă prin șanțul și cârligul lacrimal la delimitarea orificiului superior al canalului nazolacrimal',
            'articulatii': (
                'Sutura frontolacrimală (cu frontalul), sutura lacrimomaxilară (cu maxila), '
                'lama orbitală a etmoidului și procesul lacrimal al cornetului nazal inferior'
            ),
            'clinic': 'Constituie fereastra osoasă perforată în dacriocistorinostomia pentru obstrucțiile canalului nazolacrimal.',
        },
        'plates': [2, 4, 77, 46, 11],
    },

    'inferior-nasal-concha-bone': {
        'text': (
            'Cornetul nazal inferior (Concha nasalis inferior) este un os pereche independent (spre deosebire de cornetele '
            'superior și mijlociu, care aparțin etmoidului), sub formă de lamă osoasă recurbată ca un sul și fixată pe peretele '
            'lateral al fosei nazale, deasupra meatului nazal inferior.'
        ),
        'details': {
            'localizare': 'Treimea inferioară a peretelui lateral al cavității nazale',
            'repere': (
                'fața medială convexă, rugoasă și brăzdată de șanțuri vasculare (pentru plexul venos cavernos al mucoasei nazale), '
                'fața laterală concavă (plafonul meatului nazal inferior), marginea inferioară liberă, groasă și spongioasă, '
                'procesul lacrimal (anterosuperior), procesul maxilar (descendent, îngustează hiatul maxilar), '
                'procesul etmoidal (unit cu procesul uncinat al etmoidului)'
            ),
            'orificii': 'delimitează meatul nazal inferior, în care se deschide canalul nazolacrimal (valvula Hasner)',
            'articulatii': 'Creasta concală a maxilei, creasta concală a osului palatin, osul lacrimal și procesul uncinat al etmoidului',
            'clinic': 'Hipertrofia mucoasei cornetului inferior este o cauză majoră de obstrucție nazală cronică (turbinoplastie).',
        },
        'plates': [33, 34, 2, 6, 43],
    },

    'vomer': {
        'text': (
            'Vomerul (Vomer) este un os nepereche, median și plat, comparat cu fierul unui plug, care formează partea '
            'posteroinferioară a septului nazal osos și separă posterior cele două orificii nazale posterioare (coanele).'
        ),
        'details': {
            'localizare': 'Planul sagital median al cavității nazale, între corpul sfenoidului și palatul osos',
            'repere': (
                'fețele laterale plane, șanțul vomerian (oblic anteroinferior, pentru nervul nazopalatin și vasele sfenopalatine), '
                'aripile vomerului (pe marginea superioară), marginea inferioară dințată, marginea anterioară oblică, '
                'marginea posterioară liberă netedă (între cele două coane)'
            ),
            'orificii': 'canalul vomerorostral și canalul vomerovaginal (împreună cu ciocul și procesul vaginal ale sfenoidului)',
            'articulatii': (
                'Schindileza sfenovomeriană (cu ciocul sfenoidului), lama perpendiculară a etmoidului, '
                'creasta nazală a maxilelor și a oaselor palatine, cartilajul septului nazal'
            ),
            'clinic': 'Deviațiile septului nazal implică frecvent o creastă osteocartilaginoasă vomeriană.',
        },
        'plates': [35, 8, 2, 6, 43],
    },

    'hyoid-bone': {
        'text': (
            'Osul hioid (Os hyoideum) este un os nepereche, median și simetric în formă de potcoavă („U”), situat la limita dintre '
            'planșeul bucal și regiunea anterioară a gâtului (în dreptul vertebrei C3–C4). Fără articulație osoasă directă cu '
            'restul scheletului, este menținut în echilibru de aparatul ligamentar stilohioidian și de chinga mușchilor '
            'suprahioidieni, infrahioidieni, linguali și faringieni.'
        ),
        'details': {
            'localizare': 'Regiunea anterioară a gâtului, superior de cartilajul tiroid și posteroinferior de corpul mandibulei',
            'repere': (
                'corpul hioidului, creasta transversală și creasta mediană verticală de pe fața anterioară rugoasă (inserții musculare), '
                'fața posterioară concavă (raport cu membrana tirohioidiană și bursa seroasă Boyer), '
                'coarnele mari terminate printr-un tubercul posterior, coarnele mici conice (inserția ligamentului stilohioidian)'
            ),
            'articulatii': (
                'Sindesmoza stilohioidiană (cu procesul stiloid al temporalului prin ligamentul stilohioidian) și '
                'membrana tirohioidiană (cu cartilajul tiroid al laringelui)'
            ),
            'clinic': 'Fractura coarnelor mari ale hioidului are importanță medico-legală majoră în compresiunile cervicale.',
        },
        'plates': [12, 25, 24, 23, 55],
    },

    'cranium-and-maxilla': {
        'text': (
            'Craniul (Cranium) cuprinde totalitatea celor 22 de oase ale neurocraniului (frontal, etmoid, sfenoid, occipital și '
            'perechile parietale și temporale) și ale viscerocraniului (maxile, zigomatice, nazale, lacrimale, palatine, cornete '
            'inferioare, vomer și mandibulă), solidarizate prin suturi fibroase și sincondroze, cu excepția articulației mobile '
            'temporo-mandibulare.'
        ),
        'details': {
            'localizare': 'Extremitatea cefalică, articulată inferior cu atlasul (C1) prin condilii occipitali',
            'repere': (
                'calvaria (bolta craniană), exobaza și endobaza (fosele craniene anterioară, mijlocie și posterioară), '
                'punctele craniometrice mediane (gnathion, prosthion, acanthion, nasion, glabela, bregma, vertex, obelion, lambda, inion, basion, opisthion) '
                'și laterale (pterion, asterion, dacryon, stephanion, gonion), cavitățile orbitale, fosele nazale, '
                'fosa temporală, fosa infratemporală și fosa pterigopalatină'
            ),
            'orificii': (
                'gaura occipitală mare, canalele optice, fisurile orbitale superioară și inferioară, găurile rotundă, ovală, spinoasă, '
                'ruptă, jugulară, stilomastoidiană, canalul carotic, canalul hipoglosului, meaturile acustice extern și intern, '
                'găurile supraorbitară, frontală, infraorbitală și mentonieră'
            ),
            'articulatii': (
                'Suturile craniului (coronală, sagitală, lambdoidă, scuamoasă, frontală/metopică, sfenofrontală, sfenoparietală, '
                'sfenoscuamoasă, frontozigomatică, zigomaticomaxilară, temporozigomatică, frontonazală, palatine mediană și transversă), '
                'articulațiile temporo-mandibulare și atlanto-occipitale'
            ),
        },
        'plates': [2, 4, 6, 7, 8, 9, 11],
    },

    # ───────────────────────── COLOANA VERTEBRALĂ & TORACE ─────────────────────────
    'atlas-c1': {
        'text': (
            'Atlasul (C1) este prima vertebră cervicală, lipsită de corp vertebral și de proces spinos, alcătuită din două mase '
            'laterale unite printr-un arc anterior scurt și un arc posterior lung, pe care se sprijină craniul.'
        ),
        'details': {
            'localizare': 'Extremitatea superioară a coloanei cervicale, între condilii occipitali și axis (C2)',
            'repere': (
                'arcul anterior cu tuberculul anterior și foseta dintelui (fovea dentis), '
                'arcul posterior cu tuberculul posterior și șanțul arterei vertebrale (și al n. suboccipital C1), '
                'masele laterale cu fețele articulare superioare concave reniforme, fețele articulare inferioare plane și '
                'tuberculii ligamentului transvers al atlasului, procesele transverse lungi monotuberculate'
            ),
            'orificii': (
                'gaura vertebrală largă (împărțită de lig. transvers într-un compartiment anterior pt. dintele axisului și unul posterior pt. măduvă), '
                'gaura transversară (artera și venele vertebrale)'
            ),
            'articulatii': 'Articulațiile atlanto-occipitale (flexia/extensia capului) și articulațiile atlanto-axiale mediană și laterale (rotația capului)',
            'clinic': 'Căderea în vertex poate produce fractura cominutivă prin explozie a inelului atlasului (fractura Jefferson).',
        },
        'plates': [15, 17, 18],
    },

    'axis-c2': {
        'text': (
            'Axisul sau epistropheusul (C2) este a doua vertebră cervicală, caracterizată prin dintele axisului (apofiza odontoidă), '
            'pivotul vertical din jurul căruia se rotește atlasul împreună cu craniul.'
        ),
        'details': {
            'localizare': 'Coloana cervicală superioară, între atlas (C1) și vertebra C3',
            'repere': (
                'dintele axisului (vârful dintelui, fața articulară anterioară pt. arcul anterior al atlasului, '
                'fața articulară posterioară pt. lig. transvers și colul dintelui), corpul vertebral cu creasta mediană anterioară, '
                'fețele articulare superioare largi, procesele articulare inferioare, pediculii și lamele groase, '
                'procesul spinos voluminos și bifid, procesele transverse scurte'
            ),
            'orificii': 'gaura vertebrală cordiformă și găurile transversare (străbătute de artera vertebrală)',
            'articulatii': 'Atlasul (articulațiile atlanto-axiale mediană și laterale) și vertebra C3',
            'clinic': 'Fracturile bazei dintelui axisului sau ale pediculilor C2 („fractura spânzuratului”) prezintă risc major de instabilitate.',
        },
        'plates': [15, 17, 18],
    },

    'vertebra-c6': {
        'text': (
            'Vertebra cervicală a șasea (C6) prezintă toate caracterele unei vertebre cervicale tipice, remarcându-se prin '
            'dezvoltarea pronunțată a tuberculului anterior al procesului transvers — tuberculul carotic al lui Chassaignac, '
            'pe care poate fi comprimată digital artera carotidă comună.'
        ),
        'details': {
            'localizare': 'Treimea inferioară a coloanei cervicale, la nivelul cartilajului cricoid și al joncțiunii faringo-esofagiene',
            'repere': (
                'corpul mic alungit transversal cu procesele unciforme (semilunare), procesele transverse cu șanțul nervului spinal, '
                'tuberculul anterior proeminent — tuberculul carotic (Chassaignac) și tuberculul posterior, '
                'procesele articulare superioare și inferioare oblice, lamele patrulatere, procesul spinos bifid'
            ),
            'orificii': 'gaura vertebrală mare triunghiulară și găurile transversare (artera, venele și plexul simpatic vertebral)',
            'articulatii': 'Vertebrele C5 și C7 prin discuri intervertebrale, articulații zigapofizare și articulații uncovertebrale (Luschka)',
        },
        'plates': [15, 16],
    },

    'sacrum': {
        'text': (
            'Osul sacru (Os sacrum) este un os median, nepereche, triunghiular cu baza în sus și concav anterior, rezultat prin '
            'sudarea celor cinci vertebre sacrale (S1–S5). Încastrat ca o pană între cele două oase coxale, închide posterior '
            'bazinul osos și transmite greutatea trunchiului spre centura pelviană.'
        ),
        'details': {
            'localizare': 'Baza coloanei vertebrale, între vertebra L5 și coccis, articulat bilateral cu oasele coxale',
            'repere': (
                'baza sacrului, promontoriul (unghiul sacrovertebral), aripile sacrului, procesele articulare superioare, '
                'fața pelviană concavă cu cele patru linii transversale, fața dorsală convexă și rugoasă, '
                'creasta sacrală mediană (din procesele spinoase), crestele sacrale intermediare (din procesele articulare), '
                'crestele sacrale laterale (din procesele transverse), coarnele sacrale, părțile laterale cu fața auriculară '
                'și tuberozitatea sacrală (inserția ligamentelor sacroiliace interosoase), vârful sacrului'
            ),
            'orificii': (
                'canalul sacral (coada de cal și filum terminale), patru perechi de găuri sacrale anterioare / pelviene '
                '(ramurile ventrale S1–S4), patru perechi de găuri sacrale posterioare / dorsale (ramurile dorsale S1–S4), '
                'hiatul sacral (deschiderea inferioară în „V” întors a canalului sacral, mărginită de coarnele sacrale)'
            ),
            'articulatii': 'Articulația lombosacrală (cu L5), articulațiile sacroiliace (cu oasele coxale) și articulația sacrococcigiană',
            'clinic': 'Hiatul sacral reperat între coarnele sacrale servește la anestezia epidurală caudală; promontoriul este reperul conjugată obstetricale.',
        },
        'plates': [152, 153, 154, 334],
    },

    'sternum': {
        'text': (
            'Sternul (Sternum) este un os lat, nepereche și median al peretelui anterior al toracelui, format din trei piese '
            'succesive: manubriul sternal (mânerul), corpul sternului (lama) și procesul xifoid. Adăpostește măduvă hematogenă '
            'activă pe tot parcursul vieții.'
        ),
        'details': {
            'localizare': 'Linia mediană anterioară a cuștii toracice, în dreptul vertebrelor T2–T10',
            'repere': (
                'manubriul sternal, incizura jugulară (furculița sternală), incizurile claviculare, '
                'unghiul sternal (Louis — la nivelul cartilajului costal II și al vertebrei T4), corpul sternului cu crestele '
                'transversale (liniile de sudură ale sternebrelor), cele șapte perechi de incizuri costale, procesul xifoid'
            ),
            'orificii': 'orificiul sternal sau xifoidian (variantă inconstantă de osificare mediană)',
            'articulatii': 'Articulațiile sternoclaviculare și articulațiile sternocostale (cartilajele costale I–VII)',
            'clinic': 'Unghiul lui Louis este reperul clinic fundamental pentru numărarea coastelor (spațiul II intercostal).',
        },
        'plates': [178, 179],
    },

    # ───────────────────────── CENTURA SCAPULARĂ & MEMBRU SUPERIOR ─────────────────────────
    'clavicle': {
        'text': (
            'Clavicula (Clavicula) este un os lung și pereche, dublu curbat în forma literei „S” culcat (convexă anterior în '
            'cele două treimi mediale și concavă anterior în treimea laterală), întins orizontal ca un arc butant între manubriul '
            'sternal și acromionul scapulei. Este primul os din organism care își începe osificarea intrauterină.'
        ),
        'details': {
            'localizare': 'Limita anterosuperioară dintre torace și gât, deasupra primei coaste și a plexului brahial',
            'repere': (
                'extremitatea sternală (voluminoasă, cu fața articulară sternală), extremitatea acromială (turtită, cu fața articulară acromială), '
                'fața superioară subcutanată (netedă central, rugoasă la capete pt. sternocleidomastoidian, deltoid și trapez), '
                'fața inferioară rugoasă, impresiunea ligamentului costoclavicular (medial), șanțul mușchiului subclavicular (mijlociu), '
                'tuberozitatea coracoclaviculară (lateral) alcătuită din tuberculul conoid (posterior) și linia trapezoidă (anterolateral)'
            ),
            'orificii': 'gaura nutritivă a claviculei (în șanțul mușchiului subclavicular, pt. ramură din a. suprascapulară/toracoacromială)',
            'articulatii': 'Articulația sternoclaviculară (în șa, cu disc articular) și articulația acromioclaviculară (plană)',
            'clinic': 'Fracturile survin cel mai frecvent la unirea treimii medii cu treimea laterală, fragmentul medial fiind tras superior de m. sternocleidomastoidian.',
        },
        'plates': [400, 178, 403],
    },

    'scapula': {
        'text': (
            'Scapula sau omoplatul (Scapula) este un os lat, subțire și triunghiular, aplicat pe fața posterolaterală a cuștii '
            'toracice în dreptul coastelor II–VII. Oferă o suprafață vastă de inserție pentru 17 mușchi ai umărului, spatelui '
            'și brațului și poartă cavitatea glenoidă a articulației umărului.'
        ),
        'details': {
            'localizare': 'Regiunea posterosuperioară a toracelui (regiunea scapulară), în dreptul spațiilor intercostale II–VII',
            'repere': (
                'fața costală (anterioară) cu fosa subscapulară și crestele oblice, fața posterioară (dorsală), '
                'spina scapulei (cu buza superioară pt. trapez, buza inferioară pt. deltoid și tuberculul deltoidian), '
                'acromionul și unghiul acromial, fosa supraspinoasă, fosa infraspinoasă, cavitatea glenoidă, '
                'tuberculul supraglenoidian (capul lung al bicepsului), tuberculul infraglenoidian (capul lung al tricepsului), '
                'colul scapulei, procesul coracoid (inserția pectoralului mic, coracobrahialului și capului scurt al bicepsului), '
                'marginea superioară cu incizura scapulei, marginea medială (spinală), marginea laterală (axilară), '
                'unghiul superior, unghiul inferior și unghiul lateral'
            ),
            'orificii': (
                'incizura scapulei — transformată de ligamentul transvers superior al scapulei în orificiu osteofibros '
                '(prin orificiu trece nervul suprascapular, iar pe deasupra ligamentului trec vasele suprascapulare), '
                'pasajul spinoglenoidian (vasele și n. suprascapular spre fosa infraspinoasă)'
            ),
            'articulatii': 'Articulația glenohumerală (cu capul humerusului) și articulația acromioclaviculară (cu clavicula); sisaRcoza scapulotoracică',
        },
        'plates': [400, 401, 402],
    },

    'humerus': {
        'text': (
            'Humerusul (Humerus) este osul lung și pereche care formează scheletul brațului. Prezintă o epifiză proximală sferică '
            'adaptată mobilității ample a umărului, o diafiză torsionată străbătută de șanțul nervului radial și o epifiză distală '
            'lățită (paleta humerală) articulată cu ambele oase ale antebrațului.'
        ),
        'details': {
            'localizare': 'Scheletul brațului, între scapulă (proximal) și radius și ulnă (distal)',
            'repere': (
                'capul humerusului, colul anatomic, tuberculul mare — trohiterul (fațetele superioară, mijlocie și inferioară pt. '
                'coafa rotatorilor), tuberculul mic — trohinul (pt. m. subscapular), șanțul intertubercular (culisa bicipitală), '
                'creasta tuberculului mare (buza laterală) și creasta tuberculului mic (buza medială), colul chirurgical, '
                'tuberozitatea deltoidiană („V”-ul deltoidian), șanțul nervului radial (șanțul de torsiune), '
                'creasta supracondiliană laterală și creasta supracondiliană medială, procesul supracondilian (inconstant), '
                'condilul humeral cu capitulul humerusului (lateral) și trohleea humerusului (medial), '
                'fosa coronoidă, fosa radială, fosa olecraniană, epicondilul medial (epitrohleea), șanțul nervului ulnar, '
                'epicondilul lateral'
            ),
            'orificii': 'gaura nutritivă principală a diafizei (pe fața anteromedială, orientată distal) și orificiul supracondilian inconstant',
            'articulatii': 'Articulația glenohumerală (umăr) și articulația cotului (humero-ulnară și humero-radială)',
            'clinic': (
                'Trei nervi au raport direct cu osul și sunt expuși în fracturi: nervul axilar la colul chirurgical, nervul radial '
                'în șanțul diafizar și nervul ulnar în șanțul retroepitrohlean.'
            ),
        },
        'plates': [401, 402, 418],
    },

    'radius': {
        'text': (
            'Radiusul (Radius) este osul lateral al antebrațului, mai subțire proximal și voluminos distal, unde suportă aproape '
            'întreaga articulație cu masivul carpian. În mișcările de pronație și supinație se rotește și se încrucișează în „X” '
            'în jurul ulnei fixe.'
        ),
        'details': {
            'localizare': 'Partea laterală (externă, în poziție anatomică) a antebrațului, între capitulul humeral și carp',
            'repere': (
                'capul radiusului cu foseta articulară superioară și circumferința articulară, colul radiusului, '
                'tuberozitatea radiusului (bicipitală — inserția tendonului bicepsului brahial), diafiza prismatică triunghiulară, '
                'rugozitatea pronatorie (pe fața laterală, pt. m. rotund pronator), marginea interosoasă (medială), '
                'epifiza distală lățită, procesul stiloid al radiusului, creasta suprastiloidiană (pt. m. brahioradial), '
                'tuberculul dorsal (Lister — scripete pentru tendonul m. extensor lung al policelui) și șanțurile tendoanelor extensoarelor, '
                'incizura ulnară (medial), fața articulară carpiană (fațetele scafoidiană și lunariană)'
            ),
            'orificii': 'gaura nutritivă pe fața anterioară a diafizei (orientată proximal, spre cot)',
            'articulatii': 'Articulațiile humero-radială, radio-ulnară proximală, radio-ulnară distală, sindesmoza interosoasă și articulația radiocarpiană',
            'clinic': 'Fractura epifizei distale a radiusului prin cădere pe palmă (fractura Pouteau-Colles) dă deformarea clasică „în dos de furculiță”.',
        },
        'plates': [418, 419, 439],
    },

    'ulna': {
        'text': (
            'Ulna sau cubitusul (Ulna) este osul medial și stabil al antebrațului, voluminos proximal — unde scoaba sa articulară '
            'îmbrățișează trohleea humerusului ca o cheie franceză — și îngustat distal la nivelul capului ulnei.'
        ),
        'details': {
            'localizare': 'Partea medială (internă) a antebrațului, între trohleea humerusului și discul articular ulnocarpian',
            'repere': (
                'olecranul (cu vârful/ciocul olecranului și fața posterioară rugoasă pt. tricepsul brahial), '
                'procesul coronoid, incizura trohleară (semilunară), incizura radială (pe latura procesului coronoid), '
                'tuberozitatea ulnei (sub procesul coronoid, pt. m. brahial), creasta mușchiului supinator și fosa supinatorie, '
                'marginea posterioară subcutanată palpabilă pe toată lungimea, marginea interosoasă (laterală), '
                'capul ulnei cu circumferința articulară, procesul stiloid al ulnei și șanțul m. extensor ulnar al carpului'
            ),
            'orificii': 'gaura nutritivă pe fața anterioară a diafizei (orientată proximal)',
            'articulatii': 'Articulația humero-ulnară (ginglim), articulațiile radio-ulnare proximală și distală, membrana interosoasă; separată de carp prin discul articular triunghiular',
        },
        'plates': [418, 419, 439],
    },

    # ───────────────────────── CENTURA PELVIANĂ & MEMBRU INFERIOR ─────────────────────────
    'hip-bone': {
        'text': (
            'Osul coxal (Os coxae) este un os lat, voluminos și torsionat ca o elice, rezultat la pubertate prin sinostozarea în '
            'dreptul acetabulului a trei oase primare: ilionul (superior), ischionul (posteroinferior) și pubisul (anteroinferior). '
            'Cele două oase coxale formează împreună cu sacrul și coccisul bazinul osos (pelvisul).'
        ),
        'details': {
            'localizare': 'Centura pelviană, între osul sacru (posterior) și femur (lateral)',
            'repere': (
                'acetabulul (cavitatea cotiloidă) cu fața semilunară, fosa acetabulului, incizura acetabulului și șanțul supraacetabular, '
                'aripa ilionului, creasta iliacă (buza externă cu tuberculul iliac, linia intermediară și buza internă), '
                'spina iliacă anterosuperioară, spina iliacă anteroinferioară, spina iliacă posterosuperioară, spina iliacă posteroinferioară, '
                'fosa iliacă internă, linia arcuată (nenumită), fața fesieră cu liniile fesiere anterioară, posterioară și inferioară, '
                'fața auriculară și tuberozitatea iliacă, eminența iliopubiană (iliopectinee), corpul și ramura ischionului, '
                'spina ischiadică, marea incizură ischiadică, mica incizură ischiadică, tuberozitatea ischiadică, '
                'corpul și ramurile superioară și inferioară ale pubisului, creasta pectineală (pecten pubis), '
                'tuberculul pubian, creasta pubiană, fața simfizară'
            ),
            'orificii': (
                'gaura obturată (închisă aproape complet de membrana obturatorie) și șanțul obturator — transformat în canalul '
                'obturator (mănunchiul vasculo-nervos obturator), marea și mica gaură ischiadică (completate de ligamentele sacrospinoase și sacrotuberoase)'
            ),
            'articulatii': 'Articulația sacroiliacă (cu sacrul), simfiza pubiană (cu coxalul opus) și articulația coxofemurală (cu capul femurului)',
            'clinic': 'Bazinul feminin are aripile iliace mai evazate, apertura superioară ovală transversal și arcul subpubian mai larg (>80–90°) decât bazinul masculin.',
        },
        'plates': [469, 470, 334, 335],
    },

    'ilium': {
        'text': (
            'Ilionul (Os ilium) formează partea superioară, lățită în evantai, a osului coxal și cele două cincimi superioare ale '
            'acetabulului, oferind inserție mușchilor lați ai abdomenului, mușchiului iliac și mușchilor fesieri.'
        ),
        'details': {
            'localizare': 'Porțiunea superioară a osului coxal, între creasta iliacă și acetabul',
            'repere': (
                'corpul ilionului, aripa ilionului, creasta iliacă (buza externă, tuberculul iliac, linia intermediară, buza internă), '
                'spinele iliace anterosuperioară, anteroinferioară, posterosuperioară și posteroinferioară, '
                'fosa iliacă, linia arcuată, fața fesieră cu liniile fesiere anterioară, posterioară și inferioară, '
                'fața auriculară și tuberozitatea iliacă'
            ),
            'articulatii': 'Articulația sacroiliacă (cu sacrul); sudat în acetabul cu ischionul și pubisul',
        },
        'plates': [469, 334],
    },

    'femur': {
        'text': (
            'Femurul (Femur) este cel mai lung, mai voluminos și mai rezistent os al scheletului uman, formând scheletul coapsei. '
            'Diafiza sa este ușor oblică inferomedial (apropiind genunchii de axul gravitațional) și prezintă posterior o creastă '
            'rugoasă proeminentă — linia aspră.'
        ),
        'details': {
            'localizare': 'Scheletul coapsei, între acetabulul osului coxal (proximal) și tibie și patelă (distal)',
            'repere': (
                'capul femurului cu foseta capului (fovea capitis — lig. capului femural), colul femurului, '
                'trohanterul mare și fosa trohanterică, trohanterul mic (inserția m. iliopsoas), '
                'linia intertrohanterică (anterior), creasta intertrohanterică cu tuberculul pătratului femural (posterior), '
                'linia aspră (buza laterală și buza medială), tuberozitatea fesieră (și al treilea trohanter inconstant), '
                'linia pectineală și linia spirală, fața poplitee, condilul medial și condilul lateral, '
                'fosa intercondiliană și linia intercondiliană, fața patelară (trohleea femurală), '
                'epicondilul medial, tuberculul adductorului (inserția fasciculului inferior al adductorului mare), '
                'epicondilul lateral și șanțul popliteu'
            ),
            'orificii': 'una-două găuri nutritive pe linia aspră (orientate proximal) și numeroase orificii vasculare pe colul femural și în fosa intercondiliană',
            'articulatii': 'Articulația coxofemurală (șoldul) și articulația genunchiului (femuro-tibială și femuro-patelară)',
            'clinic': 'Fracturile colului femural la vârstnici pot compromite artera circumflexă femurală medială, cu risc de necroză aseptică de cap femural.',
        },
        'plates': [471, 472, 490],
    },

    'patella': {
        'text': (
            'Patela sau rotula (Patella) este cel mai mare os sesamoid al corpului, triunghiular cu baza superior și vârful '
            'inferior, înglobat în grosimea tendonului mușchiului cvadriceps femural pe fața anterioară a genunchiului.'
        ),
        'details': {
            'localizare': 'Regiunea anterioară a genunchiului, înaintea trohleei femurale',
            'repere': (
                'baza patelei (inserția tendonului cvadricipital), vârful patelei — apex patellae (originea ligamentului patelar), '
                'fața anterioară convexă, rugoasă și striată vertical, fața articulară posterioară împărțită de o creastă verticală '
                'într-o fațetă laterală mai largă și o fațetă medială mai îngustă'
            ),
            'orificii': 'multiple orificii vasculare fine pe fața anterioară rugoasă și la vârful patelei',
            'articulatii': 'Articulația femuro-patelară (cu fața patelară a femurului)',
        },
        'plates': [490, 491, 492],
    },

    'tibia': {
        'text': (
            'Tibia (Tibia) este osul medial, voluminos și portant al gambei, care preia greutatea corpului de la condilii '
            'femurali și o transmite talusului. Fața sa medială și marginea anterioară sunt situate imediat sub piele pe toată '
            'lungimea gambei.'
        ),
        'details': {
            'localizare': 'Partea anteromedială a gambei, între femur (proximal), fibulă (lateral) și talus (distal)',
            'repere': (
                'condilul medial și condilul lateral (platoul tibial), eminența intercondiliană cu tuberculii intercondilieni medial și lateral (spinele tibiei), '
                'aria intercondiliană anterioară și aria intercondiliană posterioară (inserțiile meniscurilor și ligamentelor încrucișate), '
                'fața articulară fibulară, tuberculul lui Gerdy (inserția tractului iliotibial), tuberozitatea tibiei (inserția lig. patelar), '
                'marginea anterioară subcutanată (creasta tibiei), fața medială netedă subcutanată (sus: inserția „labei de gâscă” — pes anserinus), '
                'marginea interosoasă, linia mușchiului solear (linia oblică) și creasta verticală posterioară, '
                'maleola medială cu șanțul maleolar (pt. tendoanele mm. tibial posterior și flexor lung al degetelor), '
                'incizura fibulară și fața articulară inferioară'
            ),
            'orificii': 'gaura nutritivă a tibiei (cea mai mare gaură nutritivă diafizară a scheletului, pe fața posterioară imediat sub linia solearului, orientată distal)',
            'articulatii': 'Articulația genunchiului, articulația tibiofibulară proximală, sindesmoza tibiofibulară distală și articulația talocrurală (glezna)',
            'clinic': 'Situarea subcutanată a feței mediale și a crestei anterioare face ca fracturile diafizei tibiale să fie frecvent fracturi deschise.',
        },
        'plates': [497, 498, 509],
    },

    'fibula': {
        'text': (
            'Fibula sau peroneul (Fibula) este osul lateral, lung și subțire al gambei. Nu participă la articulația genunchiului '
            'și poartă doar o mică fracțiune din greutate, dar servește drept inserție pentru numeroși mușchi ai gambei și '
            'formează prin maleola laterală scoaba externă esențială pentru stabilitatea gleznei.'
        ),
        'details': {
            'localizare': 'Partea posterolaterală a gambei, paralel cu tibia',
            'repere': (
                'capul fibulei cu fața articulară și vârful capului — apexul (apofiza stiloidă, inserția bicepsului femural și lig. colateral fibular), '
                'colul fibulei (înconjurat lateral de nervul fibular comun), diafiza cu marginea interosoasă și creasta medială, '
                'maleola laterală (coboară mai jos și mai posterior decât maleola medială), fața articulară maleolară, '
                'fosa maleolei laterale (inserția lig. talofibular posterior) și șanțul retromaleolar lateral (tendoanele mm. fibulari lung și scurt)'
            ),
            'orificii': 'gaura nutritivă pe fața posterioară a treimii mijlocii a diafizei',
            'articulatii': 'Articulația tibiofibulară proximală, membrana interosoasă crurală, sindesmoza tibiofibulară distală și articulația talocrurală',
            'clinic': 'Fracturile colului fibulei sau compresiunea aparatului ghipsat la acest nivel pot leza nervul fibular comun („piciorul căzut” / stepaj).',
        },
        'plates': [497, 498, 509],
    },

    'talus': {
        'text': (
            'Talusul sau astragalul (Talus) este osul superior al tarsului posterior, interpuse ca un distribuitor mecanic de '
            'forțe între scoaba tibioperonieră și restul oaselor piciorului. Particularitate unică între oasele tarsiene: pe talus '
            'nu se inseră niciun mușchi, doar ligamente.'
        ),
        'details': {
            'localizare': 'Vârful bolții tarsului, între scoaba maleolară (superior), calcaneu (inferior) și navicular (anterior)',
            'repere': (
                'capul talusului (fața articulară naviculară și fațeta pt. lig. calcaneonavicular plantar), '
                'colul talusului și șanțul talusului (inferior), corpul talusului cu trohleea talusului (mai lată anterior decât posterior), '
                'fața maleolară medială (în formă de virgulă) și fața maleolară laterală (triunghiulară) cu procesul lateral, '
                'procesul posterior cu tuberculul medial, tuberculul lateral (uneori independent — os trigonum) și '
                'șanțul tendonului mușchiului flexor lung al halucelui, fețele articulare calcaneene anterioară, mijlocie și posterioară'
            ),
            'orificii': 'orificii vasculare pe colul talusului și în șanțul talusului (sinusul tarsului)',
            'articulatii': 'Articulația talocrurală (glezna), articulația subtalară și articulația talocalcaneonaviculară',
            'clinic': 'Fracturile colului talusului întrerup vascularizația retrogradă a corpului, cu risc crescut de osteonecroză avasculară.',
        },
        'plates': [509, 510, 511],
    },

    'calcaneus': {
        'text': (
            'Calcaneul (Calcaneus) este cel mai voluminos și mai puternic os al tarsului, alcătuind proeminența călcâiului și '
            'stâlpul posterior de sprijin al bolții plantare longitudinale.'
        ),
        'details': {
            'localizare': 'Partea posteroinferioară a tarsului, sub talus și înapoia osului cuboid',
            'repere': (
                'tuberozitatea calcaneului (inserția tendonului calcanean Achile și bursa retrocalcaneană), '
                'procesul medial și procesul lateral al tuberozității calcaneului (pe fața plantară), tuberculul calcaneului (anterior), '
                'sustentaculum tali — susținătorul talusului și șanțul tendonului m. flexor lung al halucelui (pe fața medială), '
                'șanțul calcaneului (formează cu șanțul talusului sinusul tarsului), '
                'trohleea fibulară / tuberculul peronierilor și șanțul tendonului m. fibular lung (pe fața laterală), '
                'fețele articulare talare anterioară, mijlocie și posterioară, fața articulară cuboidiană (în șa)'
            ),
            'orificii': 'sinusul tarsului (canal osteofibros oblic delimitat împreună cu șanțul talusului, ocupat de lig. talocalcanean interosos)',
            'articulatii': 'Articulația subtalară, articulația talocalcaneonaviculară și articulația calcaneocuboidiană (articulația Chopart)',
        },
        'plates': [509, 510, 511],
    },
}


# Mapping from English names in female/male catalogs to our canonical BONE_DATA keys
ENGLISH_MAP = {
    'Frontal bone': 'frontal-bone',
    'Parietal bone': 'parietal-bone',
    'Occipital bone': 'occipital-bone',
    'Temporal bone': 'temporal-bone',
    'Sphenoid bone': 'sphenoid-bone',
    'Ethmoid bone': 'ethmoid-bone',
    'Maxilla': 'maxilla',
    'Mandible': 'mandible',
    'Zygomatic bone': 'zygomatic-bone',
    'Palatine bone': 'palatine-bone',
    'Nasal bone': 'nasal-bone',
    'Lacrimal bone': 'lacrimal-bone',
    'Inferior nasal concha bone': 'inferior-nasal-concha-bone',
    'Vomer': 'vomer',
    'Hyoid bone': 'hyoid-bone',
    'Cranium and maxilla': 'cranium-and-maxilla',
    'Atlas (C1)': 'atlas-c1',
    'Vertebral bone 1': 'atlas-c1',
    'Axis (C2)': 'axis-c2',
    'Vertebral bone 2': 'axis-c2',
    'Vertebra C6': 'vertebra-c6',
    'Mammalian cervical vertebra 6': 'vertebra-c6',
    'Sacrum': 'sacrum',
    'Sternum': 'sternum',
    'Clavicle': 'clavicle',
    'Scapula': 'scapula',
    'Humerus': 'humerus',
    'Radius': 'radius',
    'Ulna': 'ulna',
    'Hip bone': 'hip-bone',
    'Ilium': 'ilium',
    'Femur': 'femur',
    'Patella': 'patella',
    'Tibia': 'tibia',
    'Fibula': 'fibula',
    'Talus': 'talus',
    'Calcaneus': 'calcaneus',
}


def main():
    desc = json.loads(DESC_PATH.read_text(encoding='utf8'))
    items = desc['items']
    by_eng = desc['byEnglish']

    updated_items = 0
    for base_key, payload in BONE_DATA.items():
        for variant in (base_key, base_key + '-l', base_key + '-r'):
            if variant in items or variant == base_key:
                items[variant] = payload
                updated_items += 1

    updated_eng = 0
    for eng_name, base_key in ENGLISH_MAP.items():
        by_eng[eng_name] = BONE_DATA[base_key]
        updated_eng += 1

    # Also enrich typical cervical (C3, C4, C5), C7, thoracic (T1..T12), lumbar (L1..L5), ribs, carpals, tarsals, phalanges
    # with explicit foramina / rugosities where applicable so both male items and female byEnglish match 1:1
    for c_num in (3, 4, 5):
        c_entry = items.get(f'vertebra-c{c_num}')
        if c_entry:
            c_entry['details'] = {
                'localizare': f'Coloana cervicală mijlocie (vertebra C{c_num})',
                'repere': (
                    'corpul mic alungit transversal cu procesele unciforme (semilunare), pediculii cu incizurile vertebrale, '
                    'procesele transverse cu șanțul nervului spinal, tuberculul anterior și tuberculul posterior, '
                    'procesele articulare superioare și inferioare oblice, lamele vertebrale, procesul spinos scurt și bifid'
                ),
                'orificii': 'gaura vertebrală mare triunghiulară, găurile transversare (artera și venele vertebrale) și găurile intervertebrale (nervii spinali cervicali)',
                'articulatii': f'Vertebrele C{c_num-1} și C{c_num+1} prin discuri intervertebrale, articulații zigapofizare și articulații uncovertebrale (Luschka)',
            }
            by_eng[f'Mammalian cervical vertebra {c_num}'] = c_entry
            by_eng[f'Vertebra C{c_num}'] = c_entry

    c7 = items.get('vertebra-c7')
    if c7:
        c7['details']['repere'] = (
            'corpul vertebral mai voluminos (uneori cu fosetă costală inferioară), procesul spinos lung, unitubercular și '
            'puternic proeminent sub piele (inserția ligamentului nucal), procesele transverse lungi cu tubercul posterior '
            'dezvoltat și tubercul anterior șters'
        )
        c7['details']['orificii'] = 'gaura vertebrală triunghiulară și găurile transversare mici (străbătute de vena vertebrală, nu de artera vertebrală)'
        by_eng['Mammalian cervical vertebra 7'] = c7
        by_eng['Vertebra C7'] = c7

    for t_num in range(1, 13):
        t_entry = items.get(f'vertebra-t{t_num}')
        if t_entry:
            t_entry['details'].setdefault(
                'orificii',
                'gaura vertebrală aproape circulară (măduva toracică) și găurile intervertebrale (nervii spinali toracici)'
            )
            by_eng[f'Thoracic vertebra {t_num}'] = t_entry
            by_eng[f'Vertebra T{t_num}'] = t_entry

    for l_num in range(1, 6):
        l_entry = items.get(f'vertebra-l{l_num}')
        if l_entry:
            l_entry['details']['repere'] = (
                'corpul voluminos reniform, pediculii groși cu incizura vertebrală inferioară adâncă, '
                'procesele costiforme (transverse), procesele accesorii (la baza costiformelor), '
                'procesele articulare orientate sagital cu procesele mamilare pe marginea posterioară, '
                'procesul spinos masiv patrulater orizontal'
            )
            l_entry['details']['orificii'] = (
                'gaura vertebrală triunghiulară echilaterală (conul medular până la L1–L2, apoi coada de cal) și '
                'găurile intervertebrale largi (rădăcinile lombare)'
            )
            by_eng[f'Lumbar vertebra {l_num}'] = l_entry
            by_eng[f'Vertebra L{l_num}'] = l_entry

    DESC_PATH.write_text(json.dumps(desc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
    print(f'Enriched {len(BONE_DATA)} primary osteology schemas ({updated_items} item keys, {updated_eng} byEnglish keys + C/T/L series)')


if __name__ == '__main__':
    main()
