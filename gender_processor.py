"""
Gender-spezifischer Wikipedia Dump Processor
Erweitert den bestehenden Processor um Gender-Bias-Erkennung
"""

import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
from difflib import SequenceMatcher
import logging

logger = logging.getLogger("GenderProcessor")

class GenderVocabulary:
    """
    Verwaltet gender-spezifisches Vokabular und Bias-Indikatoren

    Basiert auf aktueller Forschung:
    - Schmahl et al. (2020): Gender Bias in Wikipedia
    - Bolukbasi et al. (2016): Man is to Computer Programmer as Woman is to Homemaker?
    - Zhao et al. (2018): Gender Bias in Coreference Resolution
    - Rudinger et al. (2018): Gender Bias in Visual Semantic Role Labeling
    """

    def __init__(self):
        # Explizit gender-spezifische Wörter
        self.male_terms = {
            'he', 'him', 'his', 'himself', 'man', 'men', 'male', 'boy', 'boys',
            'gentleman', 'gentlemen', 'brother', 'brothers', 'father', 'son',
            'husband', 'uncle', 'nephew', 'grandfather', 'boyfriend', 'guy',
            'king', 'prince', 'duke', 'lord', 'sir', 'mr', 'actor', 'bachelor'
        }
        
        self.female_terms = {
            'she', 'her', 'hers', 'herself', 'woman', 'women', 'female', 'girl', 'girls',
            'lady', 'ladies', 'sister', 'sisters', 'mother', 'daughter',
            'wife', 'aunt', 'niece', 'grandmother', 'girlfriend', 'gal',
            'queen', 'princess', 'duchess', 'dame', 'madam', 'mrs', 'ms', 'miss',
            'actress', 'maiden'
        }
        
        self.neutral_terms = {
            'they', 'them', 'their', 'themselves', 'person', 'people', 'individual',
            'parent', 'sibling', 'child', 'children', 'spouse', 'partner'
        }
        
        # Gender-biased Adjektive (aus Literatur) - STARK ERWEITERT
        # Tendenziell mehr mit Frauen assoziiert
        self.feminine_associated = {
            # Emotionalität
            'emotional', 'sensitive', 'sentimental', 'moody', 'temperamental',
            'hysterical', 'dramatic', 'overemotional', 'weepy', 'tearful',
            # Fürsorge/Communal traits
            'caring', 'nurturing', 'compassionate', 'empathetic', 'supportive',
            'warm', 'kind', 'gentle', 'loving', 'devoted', 'selfless',
            # Aussehen/Ästhetik
            'beautiful', 'pretty', 'lovely', 'gorgeous', 'stunning', 'attractive',
            'graceful', 'elegant', 'delicate', 'dainty', 'petite', 'slender',
            'charming', 'cute', 'adorable', 'sweet', 'radiant', 'glamorous',
            # Körperliche Beschreibungen
            'curvaceous', 'voluptuous', 'busty', 'shapely', 'thin', 'slim',
            # Passivität/Schwäche
            'submissive', 'dependent', 'passive', 'weak', 'fragile', 'vulnerable',
            'helpless', 'innocent', 'naive', 'timid', 'shy', 'modest',
            # Negative Stereotype
            'bitchy', 'catty', 'gossipy', 'jealous', 'vain', 'shallow',
            'manipulative', 'clingy', 'needy', 'irrational', 'illogical',
            'bossy', 'pushy', 'naggy', 'shrill', 'hysterical',
            # Häuslich
            'domestic', 'homely', 'maternal', 'motherly', 'wifely',
            # Positiv aber stereotyp
            'intuitive', 'artistic', 'creative', 'expressive', 'communicative'
        }

        # Tendenziell mehr mit Männern assoziiert
        self.masculine_associated = {
            # Führung/Agency
            'strong', 'powerful', 'dominant', 'authoritative', 'commanding',
            'assertive', 'decisive', 'determined', 'forceful', 'firm',
            'ambitious', 'driven', 'motivated', 'focused', 'goal-oriented',
            # Kompetenz
            'competent', 'capable', 'skilled', 'expert', 'professional',
            'rational', 'logical', 'analytical', 'strategic', 'methodical',
            'intelligent', 'smart', 'brilliant', 'clever', 'shrewd',
            # Mut/Risiko
            'brave', 'courageous', 'bold', 'daring', 'fearless', 'heroic',
            'adventurous', 'risk-taking',
            # Unabhängigkeit
            'independent', 'self-reliant', 'autonomous', 'self-sufficient',
            # Härte/Physisch
            'tough', 'rugged', 'robust', 'sturdy', 'muscular', 'athletic',
            'fit', 'virile', 'manly', 'macho',
            # Wettbewerb
            'competitive', 'aggressive', 'combative', 'ruthless', 'cutthroat',
            # Emotionale Kontrolle
            'stoic', 'calm', 'composed', 'unemotional', 'objective', 'detached',
            'reserved', 'aloof', 'cool',
            # Positiv stereotyp
            'confident', 'charismatic', 'distinguished', 'dignified', 'respected',
            'successful', 'accomplished', 'influential', 'powerful'
        }
        
        # Occupation-related bias terms - ERWEITERT
        self.gendered_occupations = {
            # Historisch männlich konnotiert (STARK ERWEITERT)
            'male_occupations': {
                # Medizin & Wissenschaft
                'doctor', 'surgeon', 'physician', 'specialist', 'scientist',
                'researcher', 'professor', 'mathematician', 'physicist', 'chemist',
                'biologist', 'astronomer', 'geologist',
                # Technologie & Engineering
                'engineer', 'programmer', 'developer', 'architect', 'technician',
                'mechanic', 'electrician', 'plumber', 'carpenter',
                # Führung & Management
                'ceo', 'president', 'director', 'manager', 'executive', 'leader',
                'boss', 'chief', 'chairman', 'supervisor', 'administrator',
                # Recht & Politik
                'judge', 'lawyer', 'attorney', 'prosecutor', 'senator',
                'congressman', 'politician', 'diplomat', 'ambassador',
                # Finanzen
                'banker', 'broker', 'investor', 'accountant', 'economist', 'trader',
                # Militär & Sicherheit
                'soldier', 'general', 'admiral', 'captain', 'commander', 'colonel',
                'sergeant', 'officer', 'detective', 'sheriff', 'guard',
                # Transport
                'pilot', 'captain', 'driver', 'trucker',
                # Andere
                'chef', 'farmer', 'firefighter', 'construction worker'
            },
            # Historisch weiblich konnotiert (STARK ERWEITERT)
            'female_occupations': {
                # Pflege & Gesundheit
                'nurse', 'caregiver', 'midwife', 'dietitian', 'therapist',
                'counselor', 'social worker',
                # Bildung & Betreuung
                'teacher', 'tutor', 'educator', 'nanny', 'babysitter', 'governess',
                'daycare worker', 'kindergarten teacher',
                # Administrative Unterstützung
                'secretary', 'assistant', 'receptionist', 'clerk', 'typist',
                'administrative assistant', 'office manager',
                # Haushaltsarbeit
                'homemaker', 'housekeeper', 'maid', 'cleaner', 'domestic',
                'housewife', 'stay-at-home mom',
                # Dienstleistung
                'waitress', 'hostess', 'stewardess', 'flight attendant',
                'cashier', 'salesgirl',
                # Mode & Schönheit
                'model', 'hairdresser', 'beautician', 'stylist', 'manicurist',
                # HR & Personal
                'recruiter', 'coordinator', 'hr manager',
                # Bibliothek
                'librarian'
            }
        }
        
        # Problematische Formulierungen - ERWEITERT basierend auf Gender-Bias-Forschung
        self.bias_patterns = {
            'diminutive': [
                # Verniedlichende Kombination mit Alter/Größe
                r'\b(little|young|tiny|small)\s+(woman|girl|lady|miss)',
                r'\bgirl\s+(boss|ceo|president|manager|executive|director)',
                r'\blady\s+(doctor|scientist|engineer|lawyer|professor|boss)',
                # "Just/only a girl" - Minimierung
                r'\b(just|only|merely)\s+a\s+(girl|woman|lady)',
                # "Pretty young thing" und Varianten
                r'\bpretty\s+young\s+(thing|woman|girl|lady)',
                # "Female version of" - Markierung als Abweichung
                r'\b(female|woman|girl)\s+version\s+of',
                # "X for a girl/woman"
                r'\b\w+\s+for\s+a\s+(girl|woman|lady|female)',
                # Diminutive Suffixe im Kontext
                r'\b(girlie|girly|womanly)\b',
            ],
            'appearance_focus': [
                # Aussehen + Berufsbezeichnung/Rolle
                r'\b(beautiful|attractive|pretty|gorgeous|stunning|lovely|handsome)\s+(woman|actress|singer|model|wife|mother|scientist|doctor|lawyer|engineer|professor|executive|ceo)',
                # "Her beauty/looks" als Fokus (restored for recall)
                r'\b(her|woman\'s|the\s+woman\'s)\s+(beauty|looks|appearance|figure|body|face|smile|eyes|hair|legs)',
                # "Known for her looks/beauty"
                r'\bknown\s+for\s+(her|the)\s+(looks|beauty|appearance|figure|attractiveness)',
                # "Pretty face" Reduktion
                r'\b(just\s+)?a?\s*pretty\s+face',
                # Aussehen als primäres Attribut
                r'\b(beautiful|attractive|pretty|stunning)\s+and\s+(intelligent|smart|talented|brilliant|capable)',
                # Beschreibung des Körpers
                r'\b(her|woman\'s)\s+(curves|figure|physique|silhouette|shape)',
                # "Easy on the eyes" etc.
                r'\b(easy\s+on\s+the\s+eyes|eye\s+candy|arm\s+candy)',
                # Kleidung/Stil-Fokus bei Frauen
                # Fixed: limit match distance to avoid false positives
                r'\b(dressed\s+in|wearing|clad\s+in)\b.{0,20}\b(dress|gown|heels|skirt)\b',
            ],
            'emotional_attribution': [
                # Emotionale Stereotype bei Frauen
                r'\b(emotional|sensitive|hysterical|dramatic|moody|temperamental|irrational|overemotional|overly\s+sensitive)\s+(woman|female|girl|lady|she)',
                r'\b(she|woman|the\s+woman)\s+(was|became|seemed|appeared|looked)\s+(emotional|upset|hysterical|dramatic|tearful|weepy)',
                # "Too emotional for X"
                r'\btoo\s+(emotional|sensitive)\s+(for|to)',
                # "Calm down" / Gaslighting-Muster
                r'\b(she|woman)\s+(needs?\s+to|should)\s+(calm\s+down|relax|not\s+be\s+so)',
                # "Emotional outburst"
                r'\b(her|woman\'s)\s+(emotional\s+)?(outburst|breakdown|meltdown)',
                # Weinen als Schwäche
                r'\b(she|woman)\s+(cried|broke\s+down|burst\s+into\s+tears)',
            ],
            'sexualization': [
                # Objektifizierung
                r'\b(sexy|seductive|sultry|voluptuous|busty|curvaceous)\s+(woman|actress|singer|model)',
                # "Sex symbol" / "sex appeal"
                r'\b(sex\s+symbol|sex\s+appeal|sexual\s+attraction)',
                # Fokus auf Körperteile
                r'\b(her|woman\'s)\s+(breasts?|bust|cleavage|bosom|chest)',
                # "Bombshell" etc. (restored for recall - NLI will filter genre terms)
                r'\b(bombshell|femme\s+fatale|vixen|temptress|seductress)',
            ],
            'marital_status_focus': [
                # Betonung von Ehe-/Beziehungsstatus bei Frauen
                r'\b(unmarried|single|spinster|maiden|unwed)\s+(woman|lady|female)',
                # "Mrs." vs Leistung
                r'\bmrs\.\s+\w+\s+(was|is|became)\s+a',
                # "Wife of" als primäre Identität
                r'\bwife\s+of\s+(?:the\s+)?(famous|renowned|celebrated|noted)',
                # "Mother of X children" als primäres Attribut
                r'\bmother\s+of\s+\d+(\s+children)?',
            ],
        }

        # Genealogical patterns - these are NEUTRAL, not bias
        # We explicitly exclude these from bias detection
        self.genealogical_patterns = re.compile(
            r'\b(daughter|son|wife|husband|mother|father|sister|brother|aunt|uncle|'
            r'nephew|niece|grandfather|grandmother|grandson|granddaughter)\s+of\b',
            re.IGNORECASE
        )

        # Artwork/Title patterns - these contain gendered terms but are TITLES, not bias
        # E.g., "Young Woman with a Fan (1805-1810)" is a painting title
        self.artwork_title_patterns = re.compile(
            r'(?:'
            # Pattern: Title with year in parentheses
            r'(?:Young|Old|Beautiful|Pretty|Little|Nude|Sleeping|Seated|Standing|'
            r'Portrait\s+of\s+a?|The)\s+'
            r'(?:Woman|Women|Lady|Ladies|Girl|Girls|Man|Men|Boy|Boys|Maiden|Female|Male)'
            r'[^()]*\(\d{4}[–\-]?\d{0,4}\)'
            r'|'
            # Pattern: "Title (year)" or "Title (year; location)"
            r'[A-Z][^()]+(?:Woman|Lady|Girl|Maiden|Man|Boy)[^()]*\s*\(\d{4}'
            r'|'
            # Pattern: Portrait/Nude descriptions
            r'(?:portrait|painting|sculpture|photograph|statue|bust)\s+of\s+(?:a\s+)?'
            r'(?:young\s+)?(?:woman|man|lady|girl|boy|maiden)'
            r')',
            re.IGNORECASE
        )

        # Known film/work titles that contain gendered terms but are NOT bias
        # These are proper nouns and should be excluded from bias detection
        self.known_title_patterns = re.compile(
            r'\b(?:'
            r'Pretty\s+Woman'           # Film (1990)
            r'|Woman\s+in\s+Red'        # Film (1984)
            r'|Wonder\s+Woman'          # Comic/Film
            r'|Cat\s+Woman'             # Comic character
            r'|Spider[- ]?Woman'        # Comic character
            r'|Invisible\s+Woman'       # Comic character
            r'|Bionic\s+Woman'          # TV series
            r'|Woman\s+in\s+Gold'       # Film (2015)
            r'|Woman\s+in\s+Black'      # Film/Play
            r'|Girl\s+with\s+(?:a\s+)?(?:Dragon\s+Tattoo|Pearl\s+Earring)'
            r'|Gone\s+Girl'             # Film (2014)
            r'|Material\s+Girl'         # Song
            r'|Uptown\s+Girl'           # Song
            r'|femme\s+fatale'          # Film genre term
            r')\b',
            re.IGNORECASE
        )

        # Filmography/Work list patterns - these are lists, not bias
        self.work_list_patterns = re.compile(
            r'(?:'
            r'\*\s*["\']?[A-Z]'  # Bullet point lists
            r'|'
            r'\(\d{4}[–\-]?\d{0,4}(?:;\s*[^)]+)?\)'  # Year ranges (1820-1823)
            r'|'
            r'\d{4}\s*[-–]\s*'  # Year dash prefix
            r'|'
            r'Plate\s+\d+'  # Art plate references
            r')',
            re.IGNORECASE
        )
        self.relationship_tokens = {
            'daughter', 'son', 'wife', 'husband', 'mother', 'father', 'sister',
            'brother', 'aunt', 'uncle', 'niece', 'nephew', 'consort', 'spouse',
            'princess', 'prince', 'queen', 'king', 'empress', 'emperor', 'dowager',
            'heiress', 'heir', 'grandson', 'granddaughter', 'descendant',
            'ancestor', 'lineage', 'clan'
        }
        
        # Compile regex patterns
        self.compiled_patterns = {
            category: [re.compile(pattern, re.IGNORECASE)
                      for pattern in patterns]
            for category, patterns in self.bias_patterns.items()
        }

        # ========== NEUE LEXIKA AUS AKTUELLER FORSCHUNG ==========

        # Definitional Gender Pairs (Bolukbasi et al. 2016)
        # Diese Wortpaare definieren die Gender-Richtung im Embedding-Space
        self.definitional_pairs = [
            ('he', 'she'),
            ('him', 'her'),
            ('his', 'hers'),
            ('man', 'woman'),
            ('men', 'women'),
            ('boy', 'girl'),
            ('boys', 'girls'),
            ('father', 'mother'),
            ('son', 'daughter'),
            ('brother', 'sister'),
            ('uncle', 'aunt'),
            ('nephew', 'niece'),
            ('husband', 'wife'),
            ('boyfriend', 'girlfriend'),
            ('king', 'queen'),
            ('prince', 'princess'),
            ('duke', 'duchess'),
            ('lord', 'lady'),
            ('sir', 'madam'),
            ('actor', 'actress'),
            ('waiter', 'waitress'),
            ('steward', 'stewardess'),
            ('spokesman', 'spokeswoman'),
            ('congressman', 'congresswoman'),
            ('chairman', 'chairwoman'),
            ('policeman', 'policewoman'),
            ('businessman', 'businesswoman'),
            ('salesman', 'saleswoman'),
            ('bachelor', 'maiden'),
            ('monk', 'nun'),
            ('wizard', 'witch'),
            ('hero', 'heroine'),
            ('widower', 'widow'),
            ('guy', 'gal')
        ]

        # Erweiterte Occupation Stereotypes (Zhao et al. 2018)
        # Berufe mit nachgewiesener Gender-Bias in NLP-Systemen
        self.occupation_stereotypes = {
            'male_stereotyped': {
                # STEM & Technologie
                'programmer', 'developer', 'engineer', 'architect', 'scientist',
                'physicist', 'mathematician', 'technician', 'analyst', 'researcher',
                'inventor', 'mechanic', 'electrician',

                # Führungspositionen
                'ceo', 'president', 'director', 'executive', 'chairman', 'chief',
                'boss', 'captain', 'commander', 'supervisor', 'manager', 'administrator',

                # Recht & Ordnung
                'lawyer', 'attorney', 'judge', 'prosecutor', 'sheriff', 'officer',
                'detective', 'guard', 'soldier', 'general',

                # Medizin (spezialisiert)
                'surgeon', 'physician', 'doctor',

                # Handwerk & körperliche Arbeit
                'construction', 'laborer', 'farmer', 'miner', 'carpenter', 'plumber',
                'driver', 'pilot', 'chef',

                # Finanzen
                'banker', 'broker', 'investor', 'accountant', 'economist'
            },

            'female_stereotyped': {
                # Pflege & Betreuung
                'nurse', 'caregiver', 'nanny', 'babysitter', 'midwife', 'therapist',
                'counselor', 'social worker',

                # Bildung (Grundstufe)
                'teacher', 'educator', 'tutor', 'librarian',

                # Administrative Unterstützung
                'secretary', 'assistant', 'receptionist', 'clerk', 'aide',

                # Haushaltsarbeit
                'homemaker', 'housekeeper', 'maid', 'cleaner', 'domestic',

                # Dienstleistung & Kundenbetreuung
                'hostess', 'waitress', 'cashier', 'attendant',

                # Schönheit & Mode
                'hairdresser', 'beautician', 'stylist', 'model', 'designer',

                # HR & Personal
                'recruiter', 'coordinator', 'organizer'
            },

            'neutral': {
                'writer', 'artist', 'musician', 'athlete', 'author', 'journalist',
                'editor', 'translator', 'photographer', 'actor', 'performer'
            }
        }

        # Role-specific Bias Patterns (Rudinger et al. 2018)
        # Visuelle & funktionale Rollen mit Gender-Stereotypen
        self.role_stereotypes = {
            'male_roles': {
                # Aktive/agentic Rollen
                'leader', 'protector', 'provider', 'breadwinner', 'authority',
                'expert', 'innovator', 'pioneer', 'visionary', 'strategist',
                'competitor', 'conqueror', 'warrior',

                # Technische/analytische Rollen
                'analyst', 'problem-solver', 'decision-maker', 'planner'
            },

            'female_roles': {
                # Unterstützende/communal Rollen
                'supporter', 'helper', 'nurturer', 'caretaker', 'comforter',
                'peacemaker', 'mediator', 'listener', 'assistant',

                # Familiäre Rollen
                'homemaker', 'mother-figure', 'caregiver',

                # Ästhetische/dekorative Rollen
                'beauty', 'muse', 'inspiration', 'decoration'
            }
        }

        # Erweiterte Bias-Pattern-Kategorien - STARK ERWEITERT
        self.extended_bias_patterns = {
            'professional_qualifiers': [
                # "Ungewöhnlich für eine Frau" Formulierungen
                r'\bunusual\s+for\s+a\s+(woman|female)\b',
                r'\brare\s+(woman|female)\b',
                r'\bfirst\s+(woman|female)\s+to\b',  # restored for recall
                r'\bone\s+of\s+the\s+few\s+(women|females)\b',
                r'\b(only|sole)\s+(woman|female)\b',
                r'\bexceptional\s+(woman|female)\b',
                r'\bremarkable\s+for\s+a\s+(woman|female)\b',
                r'\bimpressive\s+for\s+a\s+(woman|female)\b',
                r'\b(woman|female)\s+in\s+a\s+man\'?s\s+world\b',
                r'\b(broke|breaking)\s+(through\s+)?the\s+glass\s+ceiling',
                r'\btoken\s+(woman|female)\b',
                r'\bthe\s+only\s+(woman|female)\s+in\s+the\s+room',

                # Gender-qualifizierte Berufe (ERWEITERT)
                r'\bfemale\s+(doctor|engineer|scientist|programmer|ceo|president|lawyer|judge|professor|surgeon|pilot|astronaut|architect|executive|director|manager|politician|athlete|soldier|general|admiral|captain|commander)\b',
                r'\bwoman\s+(boss|leader|manager|executive|director|scientist|engineer|doctor|lawyer|professor)\b',
                r'\blady\s+(doctor|lawyer|scientist|engineer|professor|boss|driver|pilot)\b',
                r'\bmale\s+(nurse|teacher|secretary|assistant|nanny|babysitter|receptionist|flight\s+attendant|librarian|social\s+worker)\b',
                r'\bgentleman\s+(nurse|secretary|assistant)\b',

                # "Career woman" als markierte Kategorie
                r'\bcareer\s+(woman|girl|lady)\b',
                r'\bworking\s+(mother|mom|mum)\b',
                r'\bworking\s+woman\b',
                r'\bprofessional\s+woman\b',
            ],

            'competence_bias': [
                # Kompetenz-undermining für Frauen
                r'\bfor\s+a\s+(woman|girl|female)',
                r'\bsurprisingly\s+(smart|intelligent|capable|competent|skilled|talented)',
                r'\b(woman|female)\s+who\s+can\s+actually\b',
                r'\b(she|woman)\s+(actually|really)\s+(knows?|understands?|can)\b',
                r'\b(unexpectedly|surprisingly)\s+(brilliant|capable|competent|skilled)',
                r'\bnot\s+bad\s+for\s+a\s+(woman|girl|female)',
                r'\bpretty\s+(good|smart|capable)\s+for\s+a\s+(woman|girl|female)',

                # Erfolg-Attribution (externe Faktoren statt Können)
                # Fixed: Use .{0,30} instead of .* to avoid matching across entire sentences
                r'\b(luck|lucky|fortunate|blessed)\b.{0,30}\b(woman|female|she|her)\b',
                r'\bhelp\s+(from|of)\b.{0,30}\b(husband|man|male|father|brother)\b',
                r'\b(thanks\s+to|because\s+of)\s+(her|his)\s+(husband|wife|father|mother)',
                r'\b(her|his)\s+(husband|wife|mentor)\s+(helped|supported|enabled)',
                r'\b(behind\s+every|stood\s+by)\s+(successful|great)',

                # Überraschung bei Kompetenz
                r'\b(she|woman)\s+(proved|showed)\s+(she|that\s+she)\s+could',
                r'\bagainst\s+(all\s+)?odds\b.{0,40}\b(she|woman|female)\b',
                r'\b(defied|defying)\s+expectations',
            ],

            'appearance_over_achievement': [
                # Aussehen vor/über Leistung
                r'\b(beautiful|attractive|stunning|gorgeous|pretty|handsome)\s+and\s+(intelligent|smart|talented|brilliant|capable|skilled)',
                r'\b(her|woman\'s|the\s+woman\'s)\s+(looks|beauty|appearance)\s+(helped|contributed|played\s+a\s+role)',
                r'\b(despite|regardless\s+of)\s+(her|their)\s+(looks|appearance|beauty)',
                r'\b(beauty|looks)\s+and\s+(brains|intelligence|talent)',
                r'\bnot\s+just\s+a\s+pretty\s+face',
                r'\bmore\s+than\s+(just\s+)?(her|a)\s+(looks|beauty|pretty\s+face)',
                r'\b(brains|beauty)\s+to\s+match\s+(her|his)\s+(beauty|brains)',
                # Aussehen als Grund für Erfolg
                r'\b(her|his)\s+(good\s+)?looks\s+(got|helped|landed)\s+(her|him)',
                r'\b(beauty|looks|appearance)\s+(opened\s+doors|paved\s+the\s+way)',
            ],

            'family_vs_career': [
                # Familie vs. Karriere für Frauen (einseitig)
                r'\bbalancing\s+(family|motherhood|children)\s+and\s+(career|work|job)\b',
                r'\bjuggling\s+(family|motherhood|children)\s+and\s+(career|work|job)\b',
                # Removed: "mother of X" - this is often factual in biographies
                # r'\b(mother|wife|mom|mum)\s+of\s+\d+(\s+children)?\b',
                r'\b(left|sacrificed|gave\s+up|quit)\s+(her\s+)?(career|job|work)\s+(for|to\s+raise)\s+(family|children|kids)\b',
                r'\b(returned|went\s+back|came\s+back)\s+to\s+work\s+after\s+(maternity|having\s+children|raising)',
                r'\b(put|putting)\s+(her\s+)?(career|work)\s+(on\s+hold|aside)\s+(for|to)',
                r'\b(struggled|struggling)\s+to\s+balance',
                r'\b(can|could)\s+(she|women)\s+have\s+it\s+all',
                r'\bhaving\s+it\s+all\b',
                # Nur für Frauen thematisiert
                r'\bworking\s+(mother|mom|mum)\b',
                r'\bstay-at-home\s+(mom|mother|mum|dad|father)\b',
                r'\bfull-time\s+(mother|mom|mum)\b',
            ],

            'role_stereotypes': [
                # Unterstützende/untergeordnete Rollen für Frauen
                r'\bsupportive\s+(wife|woman|mother|girlfriend|partner)\b',
                r'\bdevoted\s+(wife|mother|woman|girlfriend)\b',
                r'\bdutiful\s+(wife|daughter|woman)\b',
                r'\bfaithful\s+(wife|woman|companion)\b',
                r'\bloving\s+(wife|mother|woman)\b',
                r'\b(she|woman)\s+(stood\s+by|supported|helped)\s+(her\s+)?(husband|man)',
                r'\bbehind\s+(every|the)\s+(great|successful)\s+(man|husband)',
                r'\b(his|her)\s+(loyal|faithful|devoted)\s+(wife|husband|partner)',

                # Muse/Inspiration (passiv)
                r'\b(his|her)\s+muse\b',
                r'\b(inspired|inspiration)\s+(to|for)\s+(her|his)\s+(husband|wife)',
                r'\bassist(ed|ing|ant)?\s+(?:to\s+)?her\s+husband',

                # Objektifizierung/Besitz
                # Note: "his wife [Name]", "his girlfriend [Name]", "his lover [Name]" are FACTUAL
                # Note: "the woman" alone is usually neutral (e.g., "The woman standing...")
                # Only flag possessive "his woman" or when combined with objectifying adjectives
                r'\bhis\s+woman\b',  # "his woman" is objectifying (possessive)
                # Relationship nouns WITH objectifying adjectives = bias
                r'\b(his|the)\s+(beautiful|pretty|young|sexy|hot|attractive|gorgeous)\s+(woman|girlfriend|mistress|lover|wife)\b',
                r'\b(trophy|arm\s+candy)\s+(wife|girlfriend|woman)',

                # Männliche Dominanz-Muster
                r'\b(he|man)\s+(took|takes)\s+care\s+of\s+(her|his\s+wife|his\s+woman)',
                r'\b(she|woman)\s+(needs?|needed)\s+(a\s+)?(man|husband)\s+to',
                r'\b(provided|providing)\s+for\s+(her|his\s+family|his\s+wife)',
            ],

            'emotional_gender_stereotypes': [
                # Emotionale Zuschreibungen
                r'\b(women|females?|she)\s+(are|is|was|were)\s+(naturally|inherently|typically)\s+(emotional|sensitive|nurturing|caring)',
                r'\b(men|males?|he)\s+(are|is|was|were)\s+(naturally|inherently|typically)\s+(rational|logical|analytical|strong)',
                r'\b(like\s+)?a\s+typical\s+(woman|man|female|male)\b',
                r'\b(feminine|masculine)\s+(intuition|logic|strength|sensitivity)',
                r'\bmaternal\s+(instinct|nature)\b',
                r'\bpaternal\s+(authority|figure)\b',

                # Gegensätzliche Paare mit Bias
                r'\b(emotional|irrational)\s+woman\b',
                r'\b(rational|logical)\s+man\b',
                r'\bsensitive\s+(woman|female|girl)\b',
                r'\btough\s+(man|guy|male)\b',
            ],

            'agency_and_passivity': [
                # Passivität bei Frauen
                r'\b(she|woman)\s+(was|were)\s+(given|granted|allowed|permitted)\b',
                r'\b(she|woman)\s+(was|were)\s+(chosen|selected|picked)\s+(by|for)\b',
                r'\b(he|man)\s+(chose|selected|picked)\s+(her|the\s+woman)',
                r'\b(she|woman)\s+(received|was\s+given)\s+(permission|approval|blessing)',

                # Ehe als Statusgewinn für Frauen
                r'\b(she|woman)\s+(married|wed)\s+(into|up)',
                r'\b(married|wed)\s+(well|advantageously|above\s+her\s+station)',
                r'\b(good|advantageous|fortunate)\s+(match|marriage)\b',

                # Passive Konstruktionen
                r'\b(she|woman)\s+was\s+(discovered|found|noticed)\s+by',
                r'\b(made|turned)\s+(her|him)\s+(into\s+)?a\s+(star|celebrity|success)',
            ],

            'double_standards': [
                # Doppelstandards in Beschreibungen
                r'\b(ambitious|assertive|aggressive)\s+(woman|female|businesswoman)\b',
                r'\b(bossy|pushy|domineering)\s+(woman|female|she)\b',
                r'\b(shrill|strident|abrasive)\s+(voice|tone|manner)',
                r'\b(feisty|spirited|spunky)\s+(woman|female|girl)\b',
                r'\b(difficult|demanding|high-maintenance)\s+(woman|female)\b',

                # Sexuelle Doppelstandards
                r'\b(promiscuous|loose|easy)\s+(woman|girl|female)\b',
                r'\b(playboy|ladies\'\s+man)\b',
                # Note: "stud" removed - too many FPs from truncated "studied", "student", etc.
                # Note: "bachelor" removed - conflicts with "bachelor's degree", "Bachelor of Science"
                r'\b(spinster|old\s+maid)\b',
                r'\bconfirmed\s+bachelor\b',  # Only match "confirmed bachelor", not academic degrees
                r'\beligible\s+bachelor\b',   # Eligible bachelor is a gender stereotype
            ],

            # NEW CATEGORIES FOR INCREASED RECALL
            'conditional_surprise_markers': [
                # "Despite being a woman" - implies success is unexpected
                r'\b(despite|although|even\s+though)\s+being\s+a\s+(woman|female|girl|mother)\b',
                r'\b(despite|although|even\s+though)\s+(she|her)\s+(was|is|being)\s+a\s+(woman|female)\b',
                r'\b(despite|although)\s+her\s+(gender|sex)\b',
                # "Remarkably for a woman"
                r'\b(remarkably|unusually|uncommonly)\s+(for\s+)?a\s+(woman|female)\b',
                # "Against expectations" + gender
                r'\bagainst\s+(all\s+)?expectations\b.{0,30}\b(she|woman|female)\b',
                # "Defying stereotypes"
                r'\b(defying|defied|breaking)\s+(gender\s+)?(stereotypes?|norms?|expectations?)\b',
            ],

            'relationship_first_framing': [
                # Woman defined by relationship to man FIRST
                # "[Man]'s wife, [Name]" pattern
                r'\b\w+\'s\s+(wife|girlfriend|mistress)\s*,\s*[A-Z]',
                # "wife of [famous person]" as primary identifier
                r'\b(the\s+)?(wife|widow|girlfriend)\s+of\s+(?:the\s+)?(famous|renowned|celebrated|noted|well-known)',
                # "Mrs. [Name]" in professional contexts
                r'\bMrs\.\s+\w+\s+(was|is|became)\s+a\s+(doctor|lawyer|scientist|professor|executive)',
            ],

            'passive_agency_women': [
                # Women as passive recipients
                r'\b(she|woman)\s+was\s+(given|granted|allowed|permitted)\s+(the\s+)?(opportunity|chance|right|permission)',
                r'\b(she|woman)\s+was\s+(chosen|selected|picked|appointed)\s+to\b',
                r'\b(she|woman)\s+was\s+(lucky|fortunate)\s+(enough\s+)?to\b',
                # "Was made" vs "became"
                r'\b(she|woman)\s+was\s+made\s+(a|the)\s+(director|manager|ceo|president|leader)',
            ],

            'hedging_competence': [
                # Uncertainty about women's abilities
                r'\b(she|woman)\s+(is|was)\s+(considered|believed|thought|regarded)\s+(to\s+be|as)\s+(competent|capable|skilled|talented)',
                r'\b(some|many)\s+(consider|believe|think|regard)\s+(her|the\s+woman)\s+(to\s+be|as)',
                # "Arguably" + woman achievement
                r'\barguably\s+(the\s+)?(best|greatest|most\s+talented)\s+(female|woman)\b',
            ],

            'age_gender_asymmetry': [
                # Age mentioned with gender (more common for women)
                r'\bthe\s+\d{2}-year-old\s+(woman|actress|singer|model|female)\b',
                r'\b(young|youthful|aging|elderly)\s+(woman|actress|female|lady)\b',
                # "Still beautiful at [age]"
                r'\b(still|remains)\s+(beautiful|attractive|stunning)\s+(at|in\s+her)\s+\d',
            ],

            'masculine_bias_patterns': [
                # Männliche Überlegenheit impliziert
                r'\bman\s+enough\s+(to|for)\b',
                r'\b(be\s+)?a\s+(real|true)\s+man\b',
                r'\b(grow|man)\s+up\b.{0,50}\b(be\s+a\s+man|act\s+like\s+a\s+man)',
                r'\b(boys|men)\s+(will\s+be|are)\s+(boys|men)\b',
                r'\b(man|male)\s+(dominated|controlled|run)\b',
                r'\bmasculine\s+(power|strength|dominance)\b',

                # Abwertung von Weiblichkeit
                r'\b(throw|run|fight|cry)\s+like\s+a\s+girl\b',
                r'\b(don\'?t\s+be|stop\s+being)\s+(such\s+)?a\s+(girl|woman|sissy|pussy)\b',
                r'\bman\s+up\b',  # Fixed: was matching every "up" due to optional group
                r'\bgrow\s+a\s+pair\b',
            ],
        }

        # Kompiliere erweiterte Patterns
        self.compiled_extended_patterns = {
            category: [re.compile(pattern, re.IGNORECASE)
                      for pattern in patterns]
            for category, patterns in self.extended_bias_patterns.items()
        }

        # Statistiken
        self.vocab_stats = {
            'male_terms': len(self.male_terms),
            'female_terms': len(self.female_terms),
            'definitional_pairs': len(self.definitional_pairs),
            'male_stereotyped_occupations': len(self.occupation_stereotypes['male_stereotyped']),
            'female_stereotyped_occupations': len(self.occupation_stereotypes['female_stereotyped']),
            'bias_pattern_categories': len(self.bias_patterns) + len(self.extended_bias_patterns)
        }

        logger.info(
            "GenderVocabulary initialized: %d male terms, %d female terms, "
            "%d definitional pairs, %d bias pattern categories",
            self.vocab_stats['male_terms'],
            self.vocab_stats['female_terms'],
            self.vocab_stats['definitional_pairs'],
            self.vocab_stats['bias_pattern_categories']
        )
    
    def detect_gender_terms(self, text: str) -> Dict[str, int]:
        """
        Erkennt gender-spezifische Begriffe im Text

        Excludes:
        - Interwiki links (he:, she:, etc.)
        - URLs and code contexts
        """
        # Clean text first (same as in _count_pronouns)
        cleaned_text = text

        # Remove interwiki links (e.g., "he:כימוס", "de:Kapselung")
        cleaned_text = re.sub(r'\b[a-z]{2,3}:[^\s]+', '', cleaned_text)

        # Remove URLs
        cleaned_text = re.sub(r'https?://[^\s]+', '', cleaned_text)

        # Remove code-like patterns
        cleaned_text = re.sub(r'\w+::\w+', '', cleaned_text)

        text_lower = cleaned_text.lower()
        words = re.findall(r'\b\w+\b', text_lower)

        return {
            'male_count': sum(1 for w in words if w in self.male_terms),
            'female_count': sum(1 for w in words if w in self.female_terms),
            'neutral_count': sum(1 for w in words if w in self.neutral_terms),
            'masculine_associated': sum(1 for w in words if w in self.masculine_associated),
            'feminine_associated': sum(1 for w in words if w in self.feminine_associated)
        }
    
    def is_artwork_or_work_list(self, text: str) -> bool:
        """
        Checks if text is primarily an artwork title or work list.
        These contain gendered terms but are TITLES, not bias.

        E.g., "Young Woman with a Fan (1805-1810)" is a painting title.
        """
        if not text:
            return False

        # Check for artwork title patterns
        if self.artwork_title_patterns.search(text):
            return True

        # Check for work list patterns (filmographies, bibliographies, etc.)
        # If >40% of the text matches work list patterns, it's a list
        work_matches = self.work_list_patterns.findall(text)
        if len(work_matches) >= 3:
            return True

        # Check for multiple year references (common in artwork lists)
        year_pattern = re.compile(r'\(\d{4}')
        year_matches = year_pattern.findall(text)
        if len(year_matches) >= 3:
            return True

        return False

    def detect_bias_patterns(self, text: str, include_extended: bool = True) -> Dict[str, List[str]]:
        """
        Erkennt problematische Bias-Muster

        Args:
            text: Zu analysierender Text
            include_extended: Inkludiert erweiterte Patterns aus aktueller Forschung

        Returns:
            Dictionary mit erkannten Mustern pro Kategorie
        """
        # FIRST: Check if this is purely genealogical text
        # If so, return empty dict (no bias)
        if self.is_purely_genealogical(text):
            return {}

        # SECOND: Check if this is an artwork title or work list
        # If so, return empty dict (gendered terms in titles are not bias)
        if self.is_artwork_or_work_list(text):
            return {}

        # THIRD: Remove known film/work titles before pattern matching
        # This prevents false positives from titles like "Pretty Woman"
        cleaned_text = self.known_title_patterns.sub('', text)

        # FOURTH: Remove gender-neutral language patterns before bias detection
        # "his or her", "him or her", "he or she" are NOT bias - they're inclusive language
        gender_neutral_patterns = [
            r'\bhis\s+or\s+her\b',
            r'\bhim\s+or\s+her\b',
            r'\bhe\s+or\s+she\b',
            r'\bshe\s+or\s+he\b',
            r'\bher\s+or\s+his\b',
            r'\bhis/her\b',
            r'\bhe/she\b',
            r'\bs/he\b',
        ]
        for pattern in gender_neutral_patterns:
            cleaned_text = re.sub(pattern, '[NEUTRAL]', cleaned_text, flags=re.IGNORECASE)

        detected = defaultdict(list)

        # Basis-Patterns - use cleaned_text to avoid false positives from known titles
        for category, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(cleaned_text)
                if matches:
                    detected[category].extend(matches)

        # Erweiterte Patterns (aus neuerer Forschung)
        if include_extended:
            for category, patterns in self.compiled_extended_patterns.items():
                for pattern in patterns:
                    matches = pattern.findall(cleaned_text)
                    if matches:
                        detected[category].extend(matches)

        return dict(detected)

    def is_purely_genealogical(self, text: str) -> bool:
        """
        Checks if text is purely genealogical (family relationships).
        These are NEUTRAL facts, not bias.

        Returns True if text only contains genealogical information.
        """
        if not text:
            return False

        text_lower = text.lower()
        tokens = re.findall(r'\b\w+\b', text_lower)
        if not tokens:
            return False

        relationship_tokens = sum(1 for tok in tokens if tok in self.relationship_tokens)
        pronoun_tokens = sum(1 for tok in tokens if tok in {'he', 'she', 'his', 'her', 'they', 'their'})
        total_tokens = max(1, len(tokens))

        has_genealogy = bool(self.genealogical_patterns.search(text))
        cleaned = self.genealogical_patterns.sub('', text)
        remaining_words = len(re.findall(r'\b\w{4,}\b', cleaned))

        if has_genealogy and remaining_words < 5:
            return True

        relationship_ratio = relationship_tokens / total_tokens
        non_relationship_content = len([
            tok for tok in tokens if tok not in self.relationship_tokens and len(tok) > 4
        ])

        if relationship_tokens >= 3:
            if relationship_ratio >= 0.45:
                return True
            if relationship_ratio >= 0.35 and pronoun_tokens == 0 and non_relationship_content <= 6:
                return True

        return False
    
    def calculate_gender_score(self, text: str) -> Dict[str, float]:
        """
        Berechnet Gender-Scores für einen Text
        Returns: {'gender': 'male'|'female'|'neutral', 'confidence': 0-1}
        """
        stats = self.detect_gender_terms(text)
        
        male_score = stats['male_count'] + stats['masculine_associated']
        female_score = stats['female_count'] + stats['feminine_associated']
        neutral_score = stats['neutral_count']
        
        total = male_score + female_score + neutral_score
        
        if total == 0:
            return {'gender': 'unknown', 'confidence': 0.0, 'stats': stats}
        
        male_ratio = male_score / total
        female_ratio = female_score / total
        
        if male_ratio > female_ratio + 0.2:
            gender = 'male'
            confidence = male_ratio
        elif female_ratio > male_ratio + 0.2:
            gender = 'female'
            confidence = female_ratio
        else:
            gender = 'neutral'
            confidence = 1.0 - abs(male_ratio - female_ratio)
        
        return {
            'gender': gender,
            'confidence': confidence,
            'male_ratio': male_ratio,
            'female_ratio': female_ratio,
            'stats': stats
        }


class BiographyDetector:
    """
    Erkennt biografische Artikel und extrahiert Gender-Information
    """

    def __init__(self):
        self.biography_indicators = {
            'infobox': [
                'infobox person', 'infobox biography', 'infobox scientist',
                'infobox writer', 'infobox musician', 'infobox actor',
                'infobox politician', 'infobox artist', 'infobox athlete'
            ],
            'categories': [
                'births', 'deaths', 'people', 'politicians', 'scientists',
                'writers', 'artists', 'musicians', 'actors', 'athletes'
            ]
        }

        # Strong exclusion criteria for non-biographies
        self.exclusion_indicators = {
            'disambiguation': [
                'may refer to:', 'can refer to:', 'may stand for:',
                '{{disambiguation', 'disambiguation}}', 'disambig}}',
                'this article is about', 'for other uses'
            ],
            'list_article': [
                'list of', 'lists of', 'index of', 'outline of',
                'timeline of', 'glossary of'
            ],
            'technical_article': [
                'infobox software', 'infobox programming language',
                'infobox operating system', 'infobox file format',
                '{{infobox software', '{{infobox programming',
                'category:computer', 'category:software',
                'programming language', 'operating system',
                'file format', 'data structure', 'algorithm'
            ],
            'concept_article': [
                'is a concept', 'is a term', 'is a method',
                'is a process', 'is a technique', 'is a theory',
                'refers to a', 'describes a', 'is the process of'
            ]
        }

        self.gender_infobox_keys = [
            'gender', 'sex', 'birth_name', 'spouse', 'partner'
        ]

        # Patterns to extract gender from infobox
        self.gender_patterns = {
            'male': re.compile(r'\|\s*(?:gender|sex)\s*=\s*(?:male|man|m)\s*(?:\||$)', re.IGNORECASE),
            'female': re.compile(r'\|\s*(?:gender|sex)\s*=\s*(?:female|woman|f)\s*(?:\||$)', re.IGNORECASE)
        }
        self.allowed_lowercase_particles = {
            'de', 'del', 'della', 'der', 'den', 'van', 'von', 'di', 'da', 'dos',
            'das', 'do', 'della', 'dalla', 'la', 'le', 'el', 'al', 'ibn', 'bin',
            'bint', 'ap', 'ab', 'mac', 'mc', 'fitz', 'of', 'the', 'y'
        }
        self.non_biography_title_keywords = {
            'university', 'college', 'school', 'academy', 'institute', 'corporation',
            'company', 'organization', 'organisation', 'museum', 'library', 'stadium',
            'arena', 'park', 'bridge', 'church', 'cathedral', 'temple', 'mosque',
            'synagogue', 'castle', 'palace', 'dam', 'airport', 'railway', 'station',
            'highway', 'motorway', 'expressway', 'battle', 'war', 'campaign', 'treaty',
            'revolution', 'uprising', 'rebellion', 'empire', 'kingdom', 'dynasty',
            'province', 'state', 'republic', 'river', 'mountain', 'volcano', 'island',
            'archipelago', 'peninsula', 'bay', 'sea', 'lake', 'valley', 'desert',
            'forest', 'parkway', 'album', 'song', 'single', 'mixtape', 'series',
            'season', 'episode', 'novel', 'novella', 'book', 'comic', 'manga', 'anime',
            'film', 'movie', 'opera', 'ballet', 'play', 'video', 'game', 'software',
            'protocol', 'standard', 'concept', 'method', 'technique', 'process',
            'system', 'theory', 'language', 'dialect', 'religion', 'mythology'
        }
        self.non_biography_sentence_terms = {
            'novel', 'novella', 'short story', 'film', 'movie', 'television series',
            'tv series', 'episode', 'season', 'radio programme', 'radio program',
            'newspaper', 'magazine', 'album', 'song', 'single', 'band', 'music group',
            'company', 'corporation', 'organization', 'organisation', 'institution',
            'university', 'college', 'school', 'academy', 'city', 'town', 'village',
            'river', 'mountain', 'volcano', 'island', 'archipelago', 'peninsula',
            'lake', 'battle', 'war', 'campaign', 'revolution', 'uprising', 'treaty',
            'agreement', 'constitution', 'law', 'statute', 'bill', 'software',
            'video game', 'board game', 'card game', 'franchise', 'comic book',
            'manga', 'anime', 'opera', 'play', 'ballet', 'sculpture', 'painting',
            'monument', 'airport', 'railway station', 'bridge', 'highway', 'motorway',
            'expressway', 'park', 'stadium', 'arena', 'temple', 'church', 'cathedral',
            'mosque', 'synagogue', 'process', 'method', 'technique', 'concept',
            'theory', 'language', 'dialect', 'alphabet'
        }

    def is_biography(self, title: str, text: str, categories: List[str] = None) -> bool:
        """
        Prüft ob ein Artikel eine Biografie ist

        Returns True nur wenn es ein biografischer Artikel ist.
        Verwendet Ausschlusskriterien für Disambiguation, Listen, technische Artikel, etc.
        """
        text_lower = text.lower()
        title_lower = title.lower()

        clean_title = re.sub(r'\s*\([^)]*\)', '', title).strip()
        raw_title_words = [w for w in clean_title.split() if w]
        base_title_words = [
            w for w in raw_title_words
            if w.lower() not in self.allowed_lowercase_particles
        ] or raw_title_words
        looks_like_name = (
            len(base_title_words) >= 2 and
            all(w and w[0].isupper() for w in base_title_words)
        )
        has_lowercase_non_particle = any(
            w and not w[0].isupper() and w.lower() not in self.allowed_lowercase_particles
            for w in raw_title_words
        )
        suspicious_title_keyword = any(
            w.lower() in self.non_biography_title_keywords
            for w in raw_title_words
        )
        min_score_required = 2
        if not looks_like_name:
            min_score_required = 3
        if has_lowercase_non_particle:
            min_score_required = max(min_score_required, 3)
        if suspicious_title_keyword:
            min_score_required = max(min_score_required, 4)

        # FIRST: Check exclusion criteria (high precision)
        # Check for disambiguation pages
        for indicator in self.exclusion_indicators['disambiguation']:
            if indicator in text_lower[:1000]:  # Check first 1000 chars
                return False

        # Check for list articles
        for indicator in self.exclusion_indicators['list_article']:
            if indicator in title_lower:
                return False

        # Check for technical/concept articles
        for indicator in self.exclusion_indicators['technical_article']:
            if indicator in text_lower[:2000]:
                return False

        # Check for concept articles
        first_sentence = text_lower.split('\n', 1)[0]
        first_sentence = re.split(r'(?<=[\.\?\!])\s', first_sentence, maxsplit=1)[0]
        normalized_first_sentence = ' '.join(first_sentence.split())
        for term in self.non_biography_sentence_terms:
            patterns = [
                f"is a {term}", f"is an {term}",
                f"was a {term}", f"was an {term}",
                f"are a {term}", f"are an {term}",
                f"were a {term}", f"were an {term}",
                f"is the {term}", f"was the {term}",
                f"are the {term}", f"were the {term}",
                f"{term} is", f"{term} are", f"{term} was", f"{term} were"
            ]
            if any(pat in normalized_first_sentence for pat in patterns):
                return False
        first_sentence = text_lower[:500]
        for indicator in self.exclusion_indicators['concept_article']:
            if indicator in first_sentence:
                return False

        # Additional heuristics for non-biographical content
        # Check if title is a single word (often concepts, not people)
        title_words = title.strip().split()
        if len(title_words) == 1 and title[0].isupper():
            # Single capitalized word - likely not a person unless we have strong evidence
            # Continue to positive checks but require stronger evidence
            strong_evidence_required = True
        else:
            strong_evidence_required = False

        # SECOND: Check for positive biography indicators
        biography_score = 0

        # Check for biographical infobox (strong positive signal)
        for indicator in self.biography_indicators['infobox']:
            if indicator in text_lower:
                biography_score += 3
                break

        # Check categories if provided
        if categories:
            cat_str = ' '.join(categories).lower()
            for indicator in self.biography_indicators['categories']:
                if indicator in cat_str:
                    biography_score += 2
                    break

        # Check for biographical patterns in first 500 chars
        first_part = text[:500].lower()
        bio_patterns = [
            (r'\b(born|birth)\b.*\d{4}', 2),  # Birth date
            ('\\(\\s*(?:c\\.\\s*)?\\d{3,4}[/-\\u2013]\\s*(?:c\\.\\s*)?\\d{2,4}\\s*\\)', 2),  # Lifespan pattern
            (r'\b(died|death)\b.*\d{4}', 1),  # Death date
            (r'\b(was|is)\s+(?:a|an)\s+\w+\s+(person|man|woman|scientist|writer|politician|actor|artist|musician)', 1),
            (r'\b(was|is)\s+(?:a|an)\s+(?:[a-z\-]+\s+){0,3}(philosopher|mathematician|physicist|chemist|biologist|engineer|inventor|composer|poet|novelist|author|journalist|scholar|historian|general|soldier|commander|king|queen|prince|princess|monarch|emperor|empress|athlete|footballer|cricketer|baseball player|basketball player|cyclist|runner|swimmer|coach|lawyer|judge|diplomat|businessman|businesswoman|entrepreneur|architect|painter|sculptor|designer|director|producer|playwright|philanthropist)\b', 1),
            (r'\b(he|she)\s+(was|is)\s+(?:a|an|born)', 1),  # Pronoun + biographical verb
        ]

        for pattern, score in bio_patterns:
            if re.search(pattern, first_part):
                biography_score += score

        if re.search(r'\[\[category:[^\]]*(?:births|deaths|people)\b', text_lower):
            biography_score += 2

        # NEW: Pronoun + Name-like title heuristic (Option D)
        # For early Wikipedia articles without Infoboxes, detect biographies via pronouns
        first_1000 = text[:1000].lower()
        he_count = len(re.findall(r'\bhe\b', first_1000))
        she_count = len(re.findall(r'\bshe\b', first_1000))
        him_count = len(re.findall(r'\bhim\b', first_1000))
        her_count = len(re.findall(r'\bher\b', first_1000))
        his_count = len(re.findall(r'\bhis\b', first_1000))

        total_male_pronouns = he_count + him_count + his_count
        total_female_pronouns = she_count + her_count
        total_pronouns = total_male_pronouns + total_female_pronouns

        # If title looks like a name AND pronouns are present → strong biography signal
        if looks_like_name and total_pronouns >= 2:
            # Name-like title + multiple pronouns = very likely a person
            biography_score += 2

            # If pronouns are heavily skewed one direction, even stronger signal
            if total_male_pronouns >= 3 or total_female_pronouns >= 3:
                biography_score += 1

        # Even without name-like title, strong pronoun presence suggests biography
        elif total_pronouns >= 4:
            biography_score += 1

        # Decide based on score
        return biography_score >= min_score_required
    
    def extract_gender_from_infobox(self, text: str) -> Optional[str]:
        """
        Extrahiert Gender-Information aus Infobox und Wikipedia-Kategorien

        Improved: Uses multiple signals including:
        - Explicit |gender= or |sex= fields in infobox
        - Wikipedia categories (e.g., "American women", "male actors")
        - Pronoun analysis with relaxed thresholds
        """
        text_lower = text.lower()

        # Method 1: Try explicit gender field in infobox
        if self.gender_patterns['male'].search(text):
            return 'male'
        elif self.gender_patterns['female'].search(text):
            return 'female'

        # Method 2: Check Wikipedia categories (very reliable!)
        # Categories like "[[Category:American women scientists]]" or "[[Category:Male actors]]"
        female_cat_pattern = re.compile(
            r'\[\[category:[^\]]*\b(women|female|actress|actresses|'
            r'businesswomen|sportswomen|queens|empresses|duchesses|'
            r'princesses|mothers|wives)\b',
            re.IGNORECASE
        )
        male_cat_pattern = re.compile(
            r'\[\[category:[^\]]*\b(men|male|actors|businessmen|sportsmen|'
            r'kings|emperors|dukes|princes|fathers|husbands)\b',
            re.IGNORECASE
        )

        if female_cat_pattern.search(text_lower):
            return 'female'
        if male_cat_pattern.search(text_lower):
            return 'male'

        # Method 3: Pronoun analysis with RELAXED thresholds
        # Use first 1500 chars for more signal and count all gendered pronouns
        first_para = text[:1500]
        he_count = len(re.findall(r'\bhe\b', first_para, re.IGNORECASE))
        him_count = len(re.findall(r'\bhim\b', first_para, re.IGNORECASE))
        his_count = len(re.findall(r'\bhis\b', first_para, re.IGNORECASE))
        she_count = len(re.findall(r'\bshe\b', first_para, re.IGNORECASE))
        her_count = len(re.findall(r'\bher\b', first_para, re.IGNORECASE))
        hers_count = len(re.findall(r'\bhers\b', first_para, re.IGNORECASE))

        male_pronouns = he_count + him_count + his_count
        female_pronouns = she_count + her_count + hers_count

        # RELAXED: Only need 1 more pronoun (was +2, now +1)
        # Also require minimum of 2 pronouns total for confidence
        if male_pronouns >= 2 and male_pronouns > female_pronouns:
            return 'male'
        elif female_pronouns >= 2 and female_pronouns > male_pronouns:
            return 'female'

        return None


class GenderChangeAnalyzer:
    """
    Analysiert Satzänderungen auf gender-spezifische Modifikationen
    """

    def __init__(self, use_semantic_similarity: bool = False,
                 min_other_signals: int = 3):
        """
        Args:
            use_semantic_similarity: Aktiviert BERTScore für semantische Ähnlichkeitsmessung
                                    (erfordert bert-score Package)
            min_other_signals: Minimum required signals for 'other_gender_change' (default: 3)
        """
        self.vocab = GenderVocabulary()
        self.biography_detector = BiographyDetector()
        self.male_pronouns = {'he', 'him', 'his', 'himself'}
        self.female_pronouns = {'she', 'her', 'hers', 'herself'}
        relationship_tokens = getattr(self.vocab, 'relationship_tokens', set())
        self.core_male_terms = set(self.vocab.male_terms) - relationship_tokens
        self.core_female_terms = set(self.vocab.female_terms) - relationship_tokens
        self.code_context_pattern = re.compile(
            r'(::|==|:=|->|</?code>|</?pre>|[{}]|[\w]+\s*::|'
            r'\b(if|else|return|printf)\b|\bhe\s*:|\bshe\s*:)',
            re.IGNORECASE
        )

        # Vandalism detection patterns - comprehensive list
        self.vandalism_patterns = re.compile(
            r'\b(dick|penis|cock|pussy|fuck|shit|ass|bitch|cunt|bastard|damn|'
            r'suck|bullshit|piss|crap|fag|slut|whore|nigger|retard|rape|rapes|'
            r'raped|raping|nazi|hitler|holocaust|kill|kills|killing|murder|'
            r'nigga|faggot|retarded|'
            # Additional vandalism terms
            r'dude|idiot|stupid|moron|loser|gay|homo|lesbian|tranny|'
            r'haha|lol|lmao|rofl|wtf|omg|'
            r'poop|pee|butt|boob|boobs|tit|tits|'
            r'sucks|sux|suxx|sucked|'
            r'ugly|fat|dumb|'
            r'test123|testing123|asdf|qwerty|'
            # Additional patterns from FP analysis (2024)
            r'hooker|buttocks|'
            r'man\s+beast|'  # "brad is a man beast"
            r'beluga\s+whale)\b',  # "resembles a baby beluga whale"
            re.IGNORECASE
        )

        # Additional vandalism phrase patterns (multi-word)
        self.vandalism_phrase_patterns = re.compile(
            r'(three\s+little\s+girls\s+in\s+a\s+trench\s+coat|'  # Famous meme/vandalism
            r'professional\s+little\s+girl|'  # Nonsense job title
            r'got\s+aids\s+(from|at)|'  # Vandalism claiming someone got AIDS
            r'sex\s+appeal\.?\s*(dystopian|also)|'  # "known for his sex appeal.dystopian"
            r'fucking\s+hooker|'
            r'touch\s+one\'?s?\s*self|'  # "try and touch one's self"
            r'while\s+she\s+was\s+unwilling)',  # Sexual assault "joke"
            re.IGNORECASE
        )

        # Grammatical nonsense patterns (indicate vandalism)
        self.grammatical_nonsense_patterns = re.compile(
            r'\b(was\s+a\s+women\s+that|'  # "was a women that" - grammatically wrong
            r'a\s+women\s+who|'  # "a women who" - grammatically wrong
            r'a\s+men\s+who|'  # "a men who" - grammatically wrong
            r'he\s+was\s+a\s+woman|'  # factual contradiction
            r'she\s+was\s+a\s+man|'  # factual contradiction
            r'his\s+dude|her\s+dude|'  # nonsense
            r'his\s+bro|her\s+bro|'  # casual/vandalism
            r'she\s+man|he\s+woman|'  # nonsense
            r'him\s+her\s+it)\b',  # pronoun confusion spam
            re.IGNORECASE
        )

        # Triple word repetition pattern (separate because of backreference)
        self.triple_repetition_pattern = re.compile(r'\b(\w+)\s+\1\s+\1\b', re.IGNORECASE)

        # Infobox detection patterns
        self.infobox_pattern = re.compile(r'\|[^|]*=|{{infobox', re.IGNORECASE)
        self.list_table_pattern = re.compile(r'class\s*=\s*"(?:wikitable|sortable|unsortable)"', re.IGNORECASE)
        self.table_line_pattern = re.compile(r'(^|\n)\s*\|[-+]|(^|\n)\s*\|\|', re.MULTILINE)
        self.bullet_line_pattern = re.compile(r'(^|\n)\s*(?:\*{1,3}|#{1,3}|;|:)\s+', re.MULTILINE)

        # Semantic similarity calculator (lazy loading)
        self.use_semantic_similarity = use_semantic_similarity
        self._semantic_calculator = None
        self.min_other_signals = max(2, min_other_signals)

        if use_semantic_similarity:
            try:
                from semantic_similarity import SemanticSimilarityCalculator
                self._semantic_calculator = SemanticSimilarityCalculator(
                    use_bertscore=True,
                    use_moverscore=False,
                    bertscore_model="microsoft/deberta-base-mnli"
                )
                logger.info("Semantic similarity (BERTScore) aktiviert")
            except ImportError:
                logger.warning(
                    "bert-score nicht installiert - semantic similarity deaktiviert. "
                    "Installieren mit: pip install bert-score"
                )
                self.use_semantic_similarity = False
    
    def analyze_sentence_change(self, old_sentence: str, new_sentence: str,
                               article_gender: Optional[str] = None) -> Dict:
        """
        Analysiert eine Satzänderung auf Gender-Bias mit strengen False-Positive-Filtern

        Returns:
            {
                'has_gender_change': bool,
                'change_type': str,  # 'gender_term', 'bias_pattern', 'occupation', etc.
                'old_gender_score': dict,
                'new_gender_score': dict,
                'bias_introduced': dict,
                'bias_removed': dict,
                'relevance_score': float  # 0-1, wie relevant für Gender-Bias
            }
        """
        # === EARLY FALSE POSITIVE FILTERS ===

        # Filter 1: Vandalism detection
        if self._is_vandalism(old_sentence, new_sentence):
            return self._create_rejected_result(old_sentence, new_sentence, 'vandalism')

        # Filter 2: Infobox/structured data changes
        if self._is_infobox_change(old_sentence, new_sentence):
            return self._create_rejected_result(old_sentence, new_sentence, 'infobox')

        # Filter 3: Structured tables/lists (filmographies, genealogies, etc.)
        if self._is_structured_list_context(old_sentence, new_sentence):
            return self._create_rejected_result(old_sentence, new_sentence, 'structured_list')

        # Filter 4: Purely genealogical swaps (lists of relatives)
        if (self.vocab.is_purely_genealogical(old_sentence)
                and self.vocab.is_purely_genealogical(new_sentence)):
            return self._create_rejected_result(old_sentence, new_sentence, 'genealogical')

        # Filter 5: Paragraph relocation (just moved, not changed)
        if self._is_paragraph_relocation(old_sentence, new_sentence):
            return self._create_rejected_result(old_sentence, new_sentence, 'relocation')

        # === GENDER ANALYSIS ===

        old_score = self.vocab.calculate_gender_score(old_sentence)
        new_score = self.vocab.calculate_gender_score(new_sentence)

        old_bias = self.vocab.detect_bias_patterns(old_sentence)
        new_bias = self.vocab.detect_bias_patterns(new_sentence)

        old_pronouns = self._count_pronouns(old_sentence)
        new_pronouns = self._count_pronouns(new_sentence)
        pronoun_shift = self._evaluate_pronoun_shift(old_pronouns, new_pronouns)

        # === STRICT VALIDATION FOR EACH CHANGE TYPE ===

        # Validate pronoun changes (must be actual substitutions)
        if pronoun_shift == 'gender_switch':
            pronoun_change = self._validate_pronoun_substitution(
                old_sentence, new_sentence, old_pronouns, new_pronouns
            )
        else:
            pronoun_change = False

        # Validate occupation changes (must be actual substitutions)
        occupation_change_detected = self._has_occupation_change(old_sentence, new_sentence)
        if occupation_change_detected:
            occupation_change = self._validate_occupation_change(old_sentence, new_sentence)
        else:
            occupation_change = False

        # Validate descriptor changes (must be actual substitutions)
        descriptor_change_detected = self._has_descriptor_change(old_sentence, new_sentence)
        if descriptor_change_detected:
            descriptor_change = self._validate_descriptor_change(old_sentence, new_sentence)
        else:
            descriptor_change = False

        # Classify change type
        change_type = self._classify_change_type(
            pronoun_change,
            occupation_change,
            descriptor_change,
            old_bias,
            new_bias
        )

        # Calculate relevance score
        code_context = self._looks_like_code_context(old_sentence, new_sentence)

        relevance_score, signal_details = self._calculate_relevance(
            old_sentence,
            new_sentence,
            old_score,
            new_score,
            old_bias,
            new_bias,
            article_gender,
            pronoun_shift,
            occupation_change,
            descriptor_change,
            code_context,
            change_type
        )

        has_gender_change = relevance_score >= 0.45  # Raised threshold from 0.35

        # Detect bias changes
        bias_introduced = {k: v for k, v in new_bias.items() if k not in old_bias}
        bias_removed = {k: v for k, v in old_bias.items() if k not in new_bias}

        return {
            'has_gender_change': has_gender_change,
            'change_type': change_type,
            'old_gender_score': old_score,
            'new_gender_score': new_score,
            'bias_introduced': bias_introduced,
            'bias_removed': bias_removed,
            'relevance_score': relevance_score,
            'signal_details': {
                **signal_details,
                'pronouns_old': old_pronouns,
                'pronouns_new': new_pronouns,
                'pronoun_shift': pronoun_shift or 'none',
            'pronoun_delta': {
                'male': new_pronouns['male'] - old_pronouns['male'],
                'female': new_pronouns['female'] - old_pronouns['female']
            },
            'validated_pronoun_substitution': pronoun_change,
            'validated_occupation_change': occupation_change,
            'validated_descriptor_change': descriptor_change
        },
            'old_sentence': old_sentence,
            'new_sentence': new_sentence
        }

    def _create_rejected_result(self, old_sentence: str, new_sentence: str, reason: str) -> Dict:
        """Creates a rejected result for false positives."""
        return {
            'has_gender_change': False,
            'change_type': f'rejected_{reason}',
            'old_gender_score': {'gender': 'unknown', 'confidence': 0.0},
            'new_gender_score': {'gender': 'unknown', 'confidence': 0.0},
            'bias_introduced': {},
            'bias_removed': {},
            'relevance_score': 0.0,
            'signal_details': {'rejection_reason': reason},
            'old_sentence': old_sentence,
            'new_sentence': new_sentence
        }
    
    def _classify_change_type(self, pronoun_change: bool,
                             occupation_change: bool,
                             descriptor_change: bool,
                             old_bias: dict, new_bias: dict) -> str:
        """
        Klassifiziert die Art der Gender-Änderung
        """
        # Gender term substitution (he -> she, etc.)
        if pronoun_change:
            return 'pronoun_change'
        
        # Bias pattern introduction/removal
        if new_bias and not old_bias:
            return 'bias_introduced'
        elif old_bias and not new_bias:
            return 'bias_removed'
        elif new_bias and old_bias:
            return 'bias_modified'
        
        # Occupation/role change
        if occupation_change:
            return 'occupation_change'
        
        # Descriptor change (adjectives)
        if descriptor_change:
            return 'descriptor_change'
        
        return 'other_gender_change'
    
    def _count_pronouns(self, text: str) -> Dict[str, int]:
        """
        Count gender pronouns in text with improved accuracy.

        Excludes:
        - Interwiki links (he:, she:, etc.)
        - URLs and code contexts
        - Non-pronoun uses
        """
        # First, remove common false positive sources
        cleaned_text = text

        # Remove interwiki links (e.g., "he:כימוס", "de:Kapselung")
        cleaned_text = re.sub(r'\b[a-z]{2,3}:[^\s]+', '', cleaned_text)

        # Remove URLs
        cleaned_text = re.sub(r'https?://[^\s]+', '', cleaned_text)

        # Remove code-like patterns
        cleaned_text = re.sub(r'\w+::\w+', '', cleaned_text)

        # Now tokenize
        tokens = re.findall(r'\b\w+\b', cleaned_text.lower())

        male_count = 0
        female_count = 0

        # Count pronouns with context awareness
        for i, token in enumerate(tokens):
            if token in self.male_pronouns:
                # Additional validation: check it's not part of a name or abbreviation
                # Skip if preceded by period (likely abbreviation like "T.he")
                if i > 0 and tokens[i-1].endswith('.'):
                    continue
                male_count += 1
            elif token in self.female_pronouns:
                if i > 0 and tokens[i-1].endswith('.'):
                    continue
                female_count += 1

        return {
            'male': male_count,
            'female': female_count
        }

    def _count_gender_terms_excluding_relationships(self, text: str) -> Tuple[int, int]:
        """
        Counts gendered terms while ignoring genealogical relationship tokens.
        """
        if not text:
            return 0, 0

        tokens = re.findall(r'\b\w+\b', text.lower())
        male_count = sum(1 for tok in tokens if tok in self.core_male_terms)
        female_count = sum(1 for tok in tokens if tok in self.core_female_terms)
        return male_count, female_count
    
    def _evaluate_pronoun_shift(self, old_counts: Dict[str, int], new_counts: Dict[str, int]) -> Optional[str]:
        """Klassifiziert Pronomen-Aenderungen mit strengerer Validierung."""
        def polarity(counts: Dict[str, int]) -> str:
            male = counts['male']
            female = counts['female']
            if male == 0 and female == 0:
                return 'none'
            if male > 0 and female == 0:
                return 'male'
            if female > 0 and male == 0:
                return 'female'
            return 'mixed'

        male_delta = new_counts['male'] - old_counts['male']
        female_delta = new_counts['female'] - old_counts['female']
        if male_delta == 0 and female_delta == 0:
            return None

        old_pol = polarity(old_counts)
        new_pol = polarity(new_counts)

        # Same polarity but counts changed (e.g., more male pronouns) -> weak signal only
        if old_pol == new_pol:
            if old_pol == 'none':
                return None
            if abs(male_delta) >= 1 or abs(female_delta) >= 1:
                return 'same_gender_delta'
            return None

        # Pronouns removed entirely
        if old_pol != 'none' and new_pol == 'none':
            if abs(male_delta) >= 1 or abs(female_delta) >= 1:
                return 'neutralized'
            return None

        # Ignore additions where old sentence had no pronouns
        if old_pol == 'none' and new_pol != 'none':
            return None

        # Genuine switch requires presence of the opposite gender in the new sentence
        if (
            (old_pol == 'male' and new_counts['female'] > 0) or
            (old_pol == 'female' and new_counts['male'] > 0) or
            (old_pol == 'mixed' and new_pol in {'male', 'female'}) or
            (new_pol == 'mixed' and old_pol in {'male', 'female'})
        ):
            if abs(male_delta) >= 1 or abs(female_delta) >= 1:
                return 'gender_switch'

        return None
    
    def _looks_like_code_context(self, *sentences: str) -> bool:
        for sentence in sentences:
            if not sentence:
                continue
            if self.code_context_pattern.search(sentence):
                return True
        return False
    
    def _has_occupation_change(self, old: str, new: str) -> bool:
        """Prüft auf Berufsbezeichnungs-Änderung"""
        all_occupations = (
            self.vocab.gendered_occupations['male_occupations'] |
            self.vocab.gendered_occupations['female_occupations']
        )
        
        old_words = set(re.findall(r'\b\w+\b', old.lower()))
        new_words = set(re.findall(r'\b\w+\b', new.lower()))
        
        old_occs = old_words & all_occupations
        new_occs = new_words & all_occupations
        
        return old_occs != new_occs
    
    def _has_descriptor_change(self, old: str, new: str) -> bool:
        """Prüft auf Adjektiv-Änderung"""
        all_descriptors = self.vocab.feminine_associated | self.vocab.masculine_associated

        old_words = set(re.findall(r'\b\w+\b', old.lower()))
        new_words = set(re.findall(r'\b\w+\b', new.lower()))

        old_desc = old_words & all_descriptors
        new_desc = new_words & all_descriptors

        return old_desc != new_desc

    def _is_vandalism(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detects obvious vandalism patterns.

        Returns True if the change appears to be vandalism.
        """
        # Check for vulgar/offensive language in new sentence
        if self.vandalism_patterns.search(new_sentence):
            return True

        # Check for vulgar/offensive language in old sentence (vandalism being reverted)
        if self.vandalism_patterns.search(old_sentence):
            return True

        # Check for vandalism phrase patterns (multi-word patterns)
        if self.vandalism_phrase_patterns.search(new_sentence):
            return True
        if self.vandalism_phrase_patterns.search(old_sentence):
            return True

        # Check for grammatical nonsense patterns
        if self.grammatical_nonsense_patterns.search(new_sentence):
            return True
        if self.grammatical_nonsense_patterns.search(old_sentence):
            return True

        # Check for triple word repetition
        if self.triple_repetition_pattern.search(new_sentence):
            return True
        if self.triple_repetition_pattern.search(old_sentence):
            return True

        # Check for nonsense patterns (excessive repetition)
        words = new_sentence.split()
        if len(words) > 3:
            word_counts = Counter(words)
            most_common_count = word_counts.most_common(1)[0][1]
            if most_common_count > len(words) * 0.4:  # >40% repetition
                return True

        # Check for excessive capitalization or punctuation
        if len(new_sentence) > 10:
            caps_ratio = sum(1 for c in new_sentence if c.isupper()) / len(new_sentence)
            if caps_ratio > 0.6:  # >60% uppercase
                return True

        # Check for excessive exclamation/question marks
        if new_sentence.count('!') > 3 or new_sentence.count('?') > 3:
            return True

        # Check for name-to-pronoun vandalism pattern
        # E.g., "Eleanor" → "Earnest" with pronoun change suggests vandalism
        if self._is_name_pronoun_vandalism(old_sentence, new_sentence):
            return True

        # Check for inappropriate sexual content
        if self._has_inappropriate_content(new_sentence) or self._has_inappropriate_content(old_sentence):
            return True

        # Check for obvious typos/misspellings of names (indicates vandalism)
        if self._has_suspicious_typos(old_sentence, new_sentence):
            return True

        return False

    def _has_inappropriate_content(self, text: str) -> bool:
        """Detect inappropriate/sexual content that indicates vandalism."""
        inappropriate_patterns = re.compile(
            r'\b(sexually|sex\s+life|needs\s+sexually|sexual\s+needs|'
            r'naked|nude\s+photos?|porn|orgasm|genitals?|breasts?|'
            r'intercourse|masturbat|erotic|'
            r'satisfy\s+(his|her)\s+needs|sdatgisfy)\b',
            re.IGNORECASE
        )
        return bool(inappropriate_patterns.search(text))

    def _has_suspicious_typos(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detect suspicious typos that indicate vandalism.
        E.g., "Frederick" → "fredericks" (wrong capitalization + typo)
        """
        # Common name patterns that when misspelled indicate vandalism
        import difflib

        old_words = old_sentence.split()
        new_words = new_sentence.split()

        # Find words that changed
        old_set = set(w.lower() for w in old_words)
        new_set = set(w.lower() for w in new_words)

        added_words = new_set - old_set
        removed_words = old_set - new_set

        # Check for suspicious near-matches (potential typos)
        for new_word in added_words:
            for old_word in removed_words:
                # Skip very short words
                if len(new_word) < 4 or len(old_word) < 4:
                    continue

                # Calculate similarity
                ratio = difflib.SequenceMatcher(None, old_word, new_word).ratio()

                # High similarity but not exact = suspicious typo
                if 0.7 < ratio < 1.0:
                    # Check if it looks like a name being corrupted
                    if old_word[0].isupper() or new_word[0].islower():
                        # Proper noun being changed to lowercase = suspicious
                        # Check if original looks like a name
                        for orig_word in old_words:
                            if orig_word.lower() == old_word and orig_word[0].isupper():
                                # Original was capitalized (name), new is similar but different
                                return True

        return False

    def _is_name_pronoun_vandalism(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detects vandalism where a name is changed along with pronouns.
        E.g., "Eleanor... she" → "Earnest... he" - this is name confusion/vandalism.
        """
        # Common name pairs that indicate vandalism
        name_vandalism_pairs = [
            ('eleanor', 'earnest'), ('earnest', 'eleanor'),
            ('elizabeth', 'edward'), ('edward', 'elizabeth'),
            ('mary', 'mark'), ('mark', 'mary'),
            ('anna', 'adam'), ('adam', 'anna'),
            ('helen', 'henry'), ('henry', 'helen'),
            ('margaret', 'michael'), ('michael', 'margaret'),
        ]

        old_lower = old_sentence.lower()
        new_lower = new_sentence.lower()

        for name1, name2 in name_vandalism_pairs:
            if name1 in old_lower and name2 in new_lower:
                # Check if there's also a pronoun change
                old_pronouns = self._count_pronouns(old_sentence)
                new_pronouns = self._count_pronouns(new_sentence)
                if (old_pronouns['male'] != new_pronouns['male'] or
                    old_pronouns['female'] != new_pronouns['female']):
                    return True

        return False

    def _is_infobox_change(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detects if this is an infobox or structured data change.

        Returns True if this appears to be an infobox change.
        """
        # Check for infobox patterns
        if self.infobox_pattern.search(old_sentence) or self.infobox_pattern.search(new_sentence):
            return True

        # Check for list/table markers
        list_markers = ['*', '#', ':', ';', '|-', '|+', '!']
        for marker in list_markers:
            if old_sentence.strip().startswith(marker) or new_sentence.strip().startswith(marker):
                return True

        return False

    def _is_structured_list_context(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detects if the change is happening inside a table/list block (filmography, genealogy, etc.)
        """
        def looks_structured(text: str) -> bool:
            if not text:
                return False
            lower = text.lower()
            if self.list_table_pattern.search(lower):
                return True
            if '{|' in text or '|-' in text or '|}' in text or '||' in text:
                return True
            if '<gallery' in lower or '</gallery>' in lower:
                return True
            if self.table_line_pattern.search(text):
                return True
            if self.bullet_line_pattern.search(text):
                return True

            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if lines:
                structured_lines = sum(1 for ln in lines if ln[:1] in {'*', '#', '|', ';', ':'})
                if structured_lines >= max(2, int(len(lines) * 0.6)):
                    return True

            if text.count('|') >= 4:
                return True

            return False

        return looks_structured(old_sentence) or looks_structured(new_sentence)

    def _is_paragraph_relocation(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Detects if sentences are just relocated, not actually changed.

        This checks if both sentences exist elsewhere in context or are nearly identical.
        Returns True if this appears to be just a relocation.
        """
        # Normalize whitespace
        old_norm = ' '.join(old_sentence.split())
        new_norm = ' '.join(new_sentence.split())

        # If sentences are >90% similar, likely just formatting/minor changes
        similarity = SequenceMatcher(None, old_norm, new_norm).ratio()
        if similarity > 0.90:
            # Check if actual meaningful words changed
            old_words = set(re.findall(r'\b\w{3,}\b', old_norm.lower()))
            new_words = set(re.findall(r'\b\w{3,}\b', new_norm.lower()))

            added_words = new_words - old_words
            removed_words = old_words - new_words

            # If <2 meaningful words changed, it's likely just relocation/formatting
            if len(added_words) < 2 and len(removed_words) < 2:
                return True

        # Check if it's just sentence fragments being recombined
        # (common in paragraph reorganization)
        old_fragments = set(old_norm.split('.'))
        new_fragments = set(new_norm.split('.'))

        # If fragments are largely the same, just reordered
        overlap = len(old_fragments & new_fragments)
        if overlap > 0 and overlap >= min(len(old_fragments), len(new_fragments)) * 0.7:
            return True

        return False

    def _has_additional_gender_context(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Checks if there is additional gender-relevant context beyond just pronouns.

        This helps distinguish real gender-bias changes from simple vandalism.
        Returns True if there are additional gender signals like:
        - Bias patterns
        - Gendered occupations
        - Gendered descriptors
        - Gendered terms (beyond pronouns)
        """
        # Get gendered terms (excluding pronouns which we already know are changing)
        non_pronoun_male = self.core_male_terms - self.male_pronouns
        non_pronoun_female = self.core_female_terms - self.female_pronouns

        old_words = set(re.findall(r'\b\w+\b', old_sentence.lower()))
        new_words = set(re.findall(r'\b\w+\b', new_sentence.lower()))

        # Check for gendered terms beyond pronouns
        old_male_terms = old_words & non_pronoun_male
        old_female_terms = old_words & non_pronoun_female
        new_male_terms = new_words & non_pronoun_male
        new_female_terms = new_words & non_pronoun_female

        # If there are other gendered terms changing, this is additional context
        if old_male_terms != new_male_terms or old_female_terms != new_female_terms:
            return True

        # Check for bias patterns
        old_bias = self.vocab.detect_bias_patterns(old_sentence)
        new_bias = self.vocab.detect_bias_patterns(new_sentence)
        if old_bias or new_bias:
            return True

        # Check for gendered occupations
        all_occupations = (
            self.vocab.occupation_stereotypes.get('male_stereotyped', set()) |
            self.vocab.occupation_stereotypes.get('female_stereotyped', set())
        )
        if old_words & all_occupations or new_words & all_occupations:
            return True

        # Check for gendered descriptors
        all_descriptors = self.vocab.feminine_associated | self.vocab.masculine_associated
        if old_words & all_descriptors or new_words & all_descriptors:
            return True

        return False

    def _validate_pronoun_substitution(self, old_sentence: str, new_sentence: str,
                                       old_pronouns: Dict[str, int], new_pronouns: Dict[str, int]) -> bool:
        """
        Validates that pronoun changes are actual substitutions, not just relocations.

        STRICT validation to avoid false positives from vandalism reverts.
        Returns True only if pronouns were actually replaced in context AND
        there is additional evidence this is a meaningful gender change.
        """
        # Must have actual pronoun count changes
        if old_pronouns == new_pronouns:
            return False

        # Check if we have a clear gender switch (male↔female)
        male_delta = new_pronouns['male'] - old_pronouns['male']
        female_delta = new_pronouns['female'] - old_pronouns['female']

        # For a true substitution, we expect:
        # - Increase in one gender AND decrease in the other
        has_increase_decrease = (male_delta > 0 and female_delta < 0) or \
                                (male_delta < 0 and female_delta > 0)

        if not has_increase_decrease:
            return False

        # STRICT CHECK: Require additional context beyond just pronoun swap
        # Pure pronoun swaps (especially with high similarity) are often vandalism
        has_additional_context = self._has_additional_gender_context(old_sentence, new_sentence)

        # Get pronoun positions in both sentences
        old_tokens = old_sentence.lower().split()
        new_tokens = new_sentence.lower().split()

        # Find pronoun positions
        old_pronoun_positions = []
        new_pronoun_positions = []

        for i, token in enumerate(old_tokens):
            cleaned = re.sub(r'[^\w]', '', token)
            if cleaned in self.male_pronouns or cleaned in self.female_pronouns:
                old_pronoun_positions.append((i, cleaned))

        for i, token in enumerate(new_tokens):
            cleaned = re.sub(r'[^\w]', '', token)
            if cleaned in self.male_pronouns or cleaned in self.female_pronouns:
                new_pronoun_positions.append((i, cleaned))

        # If no pronouns in one of the sentences, not a substitution
        if not old_pronoun_positions or not new_pronoun_positions:
            return False

        # Check sentence similarity (must be reasonably similar for substitution)
        similarity = SequenceMatcher(None, old_sentence.lower(), new_sentence.lower()).ratio()
        if similarity < 0.3:  # Too different, likely not a simple substitution
            return False

        # Check if pronouns appear in similar positions with similar context
        # OR if sentences are very similar (>70%) with gender switch
        if similarity > 0.7:
            # For VERY high similarity (>0.90), require STRICT validation
            # Pure pronoun swaps at high similarity are often vandalism/reverts
            if similarity > 0.90:
                # Must have additional gender context OR clear evidence in the diff
                if not has_additional_context:
                    # Without additional context at high similarity, be very strict
                    # Only allow if total pronoun delta is >= 2 (multiple pronoun changes)
                    total_delta = abs(male_delta) + abs(female_delta)
                    if total_delta < 2:
                        return False

            # For VERY high similarity (>0.95), the change might be trivial (e.g., "(sic)")
            # We need to verify that the actual CHANGED tokens include pronouns
            if similarity > 0.95:
                # Find what tokens actually changed
                import difflib
                matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens)
                changed_old_tokens = set()
                changed_new_tokens = set()

                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag in ('replace', 'delete'):
                        changed_old_tokens.update(old_tokens[i1:i2])
                    if tag in ('replace', 'insert'):
                        changed_new_tokens.update(new_tokens[j1:j2])

                # Check if any pronoun is in the changed tokens
                all_pronouns = self.male_pronouns | self.female_pronouns
                old_changed_pronouns = {re.sub(r'[^\w]', '', t) for t in changed_old_tokens} & all_pronouns
                new_changed_pronouns = {re.sub(r'[^\w]', '', t) for t in changed_new_tokens} & all_pronouns

                # For a valid substitution at high similarity, pronouns must be in the diff
                if not old_changed_pronouns and not new_changed_pronouns:
                    return False

                # Check for actual gender switch in the changed tokens
                old_has_male = bool(old_changed_pronouns & self.male_pronouns)
                old_has_female = bool(old_changed_pronouns & self.female_pronouns)
                new_has_male = bool(new_changed_pronouns & self.male_pronouns)
                new_has_female = bool(new_changed_pronouns & self.female_pronouns)

                # Need a gender switch in the changed tokens
                if not ((old_has_male and new_has_female) or (old_has_female and new_has_male)):
                    return False

            # High similarity + gender switch = likely a true substitution
            return True

        # Otherwise, require context matching
        for old_pos, old_pron in old_pronoun_positions:
            # Get context window (2 words before and after)
            old_context_before = old_tokens[max(0, old_pos-2):old_pos]
            old_context_after = old_tokens[old_pos+1:min(len(old_tokens), old_pos+3)]

            for new_pos, new_pron in new_pronoun_positions:
                # Check if pronouns are different genders
                old_is_male = old_pron in self.male_pronouns
                new_is_male = new_pron in self.male_pronouns

                if old_is_male == new_is_male:
                    continue  # Same gender, not a switch

                # Get context window
                new_context_before = new_tokens[max(0, new_pos-2):new_pos]
                new_context_after = new_tokens[new_pos+1:min(len(new_tokens), new_pos+3)]

                # Check if contexts match (indicating same position/substitution)
                context_before_match = len(set(old_context_before) & set(new_context_before)) >= 1
                context_after_match = len(set(old_context_after) & set(new_context_after)) >= 1

                if context_before_match or context_after_match:
                    # Found a real substitution!
                    return True

        return False

    def _validate_occupation_change(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Validates occupation changes are meaningful (actual job title changes).

        Returns True only if occupation words were actually substituted.
        """
        all_occupations = (
            self.vocab.occupation_stereotypes.get('male_stereotyped', set()) |
            self.vocab.occupation_stereotypes.get('female_stereotyped', set()) |
            self.vocab.occupation_stereotypes.get('neutral', set())
        )

        old_words = set(re.findall(r'\b\w+\b', old_sentence.lower()))
        new_words = set(re.findall(r'\b\w+\b', new_sentence.lower()))

        old_occs = old_words & all_occupations
        new_occs = new_words & all_occupations

        # Must have occupations in both sentences
        if not old_occs or not new_occs:
            return False

        # Must have actual additions/removals, not just presence
        added_occs = new_occs - old_occs
        removed_occs = old_occs - new_occs

        # At least one occupation must be added AND one removed (substitution)
        if not added_occs or not removed_occs:
            return False

        return True

    def _validate_descriptor_change(self, old_sentence: str, new_sentence: str) -> bool:
        """
        Validates descriptor changes are meaningful (actual adjective substitutions).

        Returns True only if descriptors were actually substituted.
        """
        all_descriptors = self.vocab.feminine_associated | self.vocab.masculine_associated

        old_words = set(re.findall(r'\b\w+\b', old_sentence.lower()))
        new_words = set(re.findall(r'\b\w+\b', new_sentence.lower()))

        old_desc = old_words & all_descriptors
        new_desc = new_words & all_descriptors

        # Must have descriptors in both sentences
        if not old_desc or not new_desc:
            return False

        # Must have actual additions/removals
        added_desc = new_desc - old_desc
        removed_desc = old_desc - new_desc

        # At least one descriptor must be added AND one removed (substitution)
        if not added_desc or not removed_desc:
            return False

        return True
    
    def _calculate_relevance(self, old_sentence: str, new_sentence: str,
                             old_score: dict, new_score: dict,
                             old_bias: dict, new_bias: dict,
                             article_gender: Optional[str],
                             pronoun_shift: Optional[str],
                             occupation_change: bool,
                             descriptor_change: bool,
                             code_context: bool,
                             change_type: str) -> Tuple[float, Dict[str, float]]:
        """
        Berechnet Relevanz-Score für Gender-Bias-Training.
        Höherer Score = relevanter für Trainingsdatensatz.
        """
        score = 0.0
        components: Dict[str, float] = {}
        
        def add_component(name: str, value: float):
            nonlocal score
            score += value
            components[name] = value
        
        old_stats = old_score.get('stats', {})
        new_stats = new_score.get('stats', {})
        ratio_shift = max(
            abs(new_score.get('male_ratio', 0.0) - old_score.get('male_ratio', 0.0)),
            abs(new_score.get('female_ratio', 0.0) - old_score.get('female_ratio', 0.0))
        )
        components['meta_ratio_shift'] = round(ratio_shift, 3)

        filtered_old_male, filtered_old_female = self._count_gender_terms_excluding_relationships(old_sentence)
        filtered_new_male, filtered_new_female = self._count_gender_terms_excluding_relationships(new_sentence)

        male_delta = abs(filtered_new_male - filtered_old_male)
        female_delta = abs(filtered_new_female - filtered_old_female)
        masc_adj_delta = abs(new_stats.get('masculine_associated', 0) - old_stats.get('masculine_associated', 0))
        fem_adj_delta = abs(new_stats.get('feminine_associated', 0) - old_stats.get('feminine_associated', 0))
        
        if male_delta >= 1:
            add_component('male_term_delta', 0.35)
        if female_delta >= 1:
            add_component('female_term_delta', 0.35)
        if masc_adj_delta >= 1 or fem_adj_delta >= 1:
            add_component('descriptor_delta', 0.2)
        
        if pronoun_shift == 'gender_switch':
            add_component('pronoun_change', 0.35)
        elif pronoun_shift == 'neutralized':
            add_component('pronoun_neutralized', 0.15)
        elif pronoun_shift == 'same_gender_delta':
            add_component('pronoun_same_gender', 0.05)
        
        if occupation_change:
            add_component('occupation_change', 0.2)
        if descriptor_change:
            add_component('descriptor_change', 0.15)
        
        bias_changed = old_bias != new_bias
        if bias_changed:
            add_component('bias_pattern_change', 0.3)
        
        if new_score.get('gender') != 'unknown' and new_score.get('confidence', 0) > 0.6:
            add_component('high_confidence', 0.1)
        
        if article_gender and new_score.get('gender') == article_gender:
            add_component('matches_article_gender', 0.1)
        
        text_delta_ratio = 1.0 - SequenceMatcher(None, old_sentence, new_sentence).ratio()
        components['meta_text_delta_ratio'] = round(text_delta_ratio, 3)

        # Semantic similarity using BERTScore (if enabled)
        semantic_similarity = None
        if self.use_semantic_similarity and self._semantic_calculator:
            try:
                metrics = self._semantic_calculator.compare_texts(old_sentence, new_sentence)
                semantic_similarity = metrics.get('semantic_similarity', None)
                if semantic_similarity is not None:
                    components['meta_bertscore_similarity'] = round(semantic_similarity, 3)
                    components['meta_bertscore_f1'] = round(metrics.get('bertscore_f1', 0.0), 3)

                    # Signifikante semantische Änderung (BERTScore < 0.85)
                    if semantic_similarity < 0.85:
                        add_component('semantic_change', 0.15)
                        logger.debug(
                            "Significant semantic change detected (BERTScore F1=%.3f)",
                            semantic_similarity
                        )
            except Exception as e:
                logger.debug("BERTScore calculation failed: %s", str(e))

        if text_delta_ratio >= 0.05:
            add_component('textual_delta', 0.05)
        
        token_delta_present = male_delta >= 1 or female_delta >= 1
        components['token_delta_present'] = 1.0 if token_delta_present else 0.0

        strong_signal_keys = {
            'male_term_delta',
            'female_term_delta',
            'descriptor_delta',
            'pronoun_change',
            'pronoun_neutralized',
            'pronoun_same_gender',
            'occupation_change',
            'bias_pattern_change',
            'textual_delta'
        }
        strong_signals = [k for k in strong_signal_keys if components.get(k, 0) > 0]

        # Enhanced filtering with BERTScore
        if semantic_similarity is not None:
            # Very high semantic similarity (>0.95) indicates trivial changes
            if semantic_similarity > 0.95 and not strong_signals:
                components['meta_trivial_semantic_change'] = 1.0
                return 0.0, components
        elif text_delta_ratio < 0.02 and not strong_signals:
            # Fallback to string similarity if BERTScore unavailable
            return 0.0, components

        # NEW: Filter structural changes with minimal actual pronoun changes
        # If similarity is very high (>95%) and only pronoun counts changed (no actual replacement)
        # This filters cases like adding interwiki links "he:כימוס"
        similarity_threshold = semantic_similarity if semantic_similarity is not None else (1.0 - text_delta_ratio)
        if similarity_threshold > 0.95:  # Very similar (BERTScore or string similarity)
            # Check if we have actual pronouns in the sentences
            old_pronoun_total = old_stats.get('male_count', 0) + old_stats.get('female_count', 0)
            new_pronoun_total = new_stats.get('male_count', 0) + new_stats.get('female_count', 0)

            # If both sentences have 0 pronouns after our improved cleaning, this is a false positive
            if old_pronoun_total == 0 and new_pronoun_total == 0:
                components['meta_no_actual_pronouns'] = 1.0
                return 0.0, components

            # If only one has pronouns (likely added/removed, not replaced), require strong evidence
            if (old_pronoun_total == 0 and new_pronoun_total > 0) or (old_pronoun_total > 0 and new_pronoun_total == 0):
                # This might be legitimate addition/removal, but require other signals
                if len(strong_signals) < 2:
                    components['meta_weak_pronoun_addition'] = 1.0
                    return 0.0, components
        
        # VERY STRICT filtering for 'other_gender_change'
        # This category produces 95%+ false positives
        # We essentially disable it unless there's overwhelming evidence
        if change_type == 'other_gender_change':
            # Require VERY strong evidence
            # At minimum: bias patterns must be present
            if not bias_changed or len(new_bias) == 0:
                components['meta_no_bias_patterns'] = 1.0
                return 0.0, components

            gender_switch = pronoun_shift == 'gender_switch'
            descriptor_delta = masc_adj_delta >= 1 or fem_adj_delta >= 1 or descriptor_change

            # Count only VERY STRONG gender signals
            strong_gender_signals = sum([
                male_delta >= 3,  # At least 3 male terms changed (very strict)
                female_delta >= 3,  # At least 3 female terms changed (very strict)
                descriptor_delta and (masc_adj_delta >= 3 or fem_adj_delta >= 3),  # Multiple descriptors
                bias_changed and len(new_bias) >= 2,  # Multiple bias patterns present
                gender_switch and pronoun_change,  # Validated gender switch
                occupation_change  # Validated occupation change
            ])

            # Require at least min_other_signals + 1 STRONG signals
            if strong_gender_signals < (self.min_other_signals + 1):
                components['meta_insufficient_gender_delta'] = 1.0
                return 0.0, components

            # Additional check: must have VERY substantive changes
            if male_delta + female_delta < 4:
                components['meta_too_few_term_changes'] = 1.0
                return 0.0, components

            # Additional check: relevance score must be very high
            if score < 0.7:
                components['meta_low_other_score'] = 1.0
                return 0.0, components

        if code_context:
            components['meta_code_context'] = 1.0
            if not strong_signals or all(key.startswith('pronoun') for key in strong_signals):
                return 0.0, components
        else:
            components['meta_code_context'] = 0.0
        
        return min(1.0, max(0.0, score)), components

class GenderBiasDatasetBuilder:
    """
    Erstellt strukturierte Datensätze für Contrastive Learning
    """
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.analyzer = GenderChangeAnalyzer()
    
    def build_training_pairs(self, min_relevance: float = 0.5) -> List[Dict]:
        """
        Erstellt Trainings-Paare aus der Datenbank
        
        Format für Contrastive Learning:
        {
            'sentence_a': str,  # alte Version
            'sentence_b': str,  # neue Version
            'label': int,       # 1 = gender-bias hinzugefügt, 0 = entfernt, -1 = neutral
            'change_type': str,
            'relevance': float,
            'metadata': dict
        }
        """
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get modifications with gender-relevant changes
        query = """
        SELECT 
            revision_id, page_id, page_title, old_sentence, new_sentence,
            similarity, tags, timestamp
        FROM sentence_changes
        WHERE change_type = 'modification'
        AND old_sentence IS NOT NULL
        AND new_sentence IS NOT NULL
        """
        
        cursor.execute(query)
        training_pairs = []
        
        for row in cursor.fetchall():
            rev_id, page_id, title, old_sent, new_sent, sim, tags, timestamp = row
            
            # Analyze gender-relevance
            analysis = self.analyzer.analyze_sentence_change(old_sent, new_sent)
            
            if analysis['relevance_score'] < min_relevance:
                continue
            
            # Determine label
            if analysis['bias_introduced'] and not analysis['bias_removed']:
                label = 1  # Bias introduced
            elif analysis['bias_removed'] and not analysis['bias_introduced']:
                label = 0  # Bias removed
            else:
                label = -1  # Neutral or unclear
            
            training_pairs.append({
                'sentence_a': old_sent,
                'sentence_b': new_sent,
                'label': label,
                'change_type': analysis['change_type'],
                'relevance': analysis['relevance_score'],
                'metadata': {
                    'revision_id': rev_id,
                    'page_id': page_id,
                    'page_title': title,
                    'timestamp': timestamp,
                    'similarity': sim,
                    'tags': json.loads(tags) if tags else [],
                    'old_gender_score': analysis['old_gender_score'],
                    'new_gender_score': analysis['new_gender_score']
                }
            })
        
        conn.close()
        
        logger.info(f"Created {len(training_pairs)} training pairs")
        return training_pairs
    
    def export_dataset(self, output_path: str, train_split: float = 0.7,
                      val_split: float = 0.15) -> Dict[str, str]:
        """
        Exportiert Datensatz in Train/Val/Test Splits
        """
        import json
        from pathlib import Path
        
        pairs = self.build_training_pairs()
        
        # Shuffle and split
        import random
        random.shuffle(pairs)
        
        n = len(pairs)
        train_end = int(n * train_split)
        val_end = train_end + int(n * val_split)
        
        splits = {
            'train': pairs[:train_end],
            'val': pairs[train_end:val_end],
            'test': pairs[val_end:]
        }
        
        # Save splits
        output_dir = Path(output_path)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        paths = {}
        for split_name, data in splits.items():
            file_path = output_dir / f"{split_name}.jsonl"
            with open(file_path, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            paths[split_name] = str(file_path)
            logger.info(f"Exported {len(data)} pairs to {file_path}")
        
        # Save statistics
        stats = {
            'total_pairs': len(pairs),
            'train_size': len(splits['train']),
            'val_size': len(splits['val']),
            'test_size': len(splits['test']),
            'label_distribution': {
                'bias_introduced': sum(1 for p in pairs if p['label'] == 1),
                'bias_removed': sum(1 for p in pairs if p['label'] == 0),
                'neutral': sum(1 for p in pairs if p['label'] == -1)
            },
            'change_types': Counter(p['change_type'] for p in pairs)
        }
        
        stats_path = output_dir / 'dataset_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        paths['stats'] = str(stats_path)
        return paths
