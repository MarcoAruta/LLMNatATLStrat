import ply.lex as lex
import ply.yacc as yacc


LAST_PARSE_ERROR = None
LAST_LEX_ERROR = None


# =========================
# Tokens
# =========================

tokens = (
    'LPAREN',
    'RPAREN',
    'AND',
    'OR',
    'NOT',
    'IMPLIES',
    'UNTIL',
    'GLOBALLY',
    'NEXT',
    'EVENTUALLY',
    'PROP',
    'FORALL',
    'EXIST'
)


# =========================
# Lexer
# =========================

t_LPAREN = r'\('
t_RPAREN = r'\)'

t_AND = r'&&|\&'
t_OR = r'\|\||\|'
t_NOT = r'!|¬'
t_IMPLIES = r'->|>'

# Uppercase CTL operators.
# Important:
# AX is intentionally tokenized as FORALL + NEXT.
# AU is intentionally tokenized as FORALL + UNTIL.
t_FORALL = r'A'
t_EXIST = r'E'
t_UNTIL = r'U'
t_GLOBALLY = r'G'
t_NEXT = r'X'
t_EVENTUALLY = r'F'

t_ignore = ' \t\r\n'


reserved_words = {
    'and': 'AND',
    'or': 'OR',
    'not': 'NOT',
    'implies': 'IMPLIES',
    'until': 'UNTIL',
    'globally': 'GLOBALLY',
    'always': 'GLOBALLY',
    'next': 'NEXT',
    'eventually': 'EVENTUALLY',
    'forall': 'FORALL',
    'exist': 'EXIST',
    'exists': 'EXIST'
}


def t_PROP(t):
    r'[a-z][a-z0-9_]*'
    t.type = reserved_words.get(t.value, 'PROP')
    return t


def t_error(t):
    global LAST_LEX_ERROR
    LAST_LEX_ERROR = f"Illegal character {t.value[0]!r} at position {t.lexpos}"
    t.lexer.skip(1)


# =========================
# Precedence
# =========================

precedence = (
    ('right', 'IMPLIES'),
    ('left', 'OR'),
    ('left', 'AND'),
    ('right', 'NOT'),
)


# =========================
# Grammar
# =========================

def p_expression_binary(p):
    '''expression : expression AND expression
                  | expression OR expression
                  | expression IMPLIES expression'''
    p[0] = (p[2], p[1], p[3])


def p_expression_until_parenthesized(p):
    '''expression : FORALL LPAREN expression UNTIL expression RPAREN
                  | EXIST LPAREN expression UNTIL expression RPAREN'''
    p[0] = (p[1] + p[4], p[3], p[5])


def p_expression_until_legacy(p):
    '''expression : FORALL expression UNTIL expression
                  | EXIST expression UNTIL expression'''
    p[0] = (p[1] + p[3], p[2], p[4])


def p_expression_unary_split(p):
    '''expression : FORALL GLOBALLY expression
                  | FORALL NEXT expression
                  | FORALL EVENTUALLY expression
                  | EXIST GLOBALLY expression
                  | EXIST NEXT expression
                  | EXIST EVENTUALLY expression'''
    p[0] = (p[1] + p[2], p[3])


def p_expression_not(p):
    '''expression : NOT expression'''
    p[0] = (p[1], p[2])


def p_expression_group(p):
    '''expression : LPAREN expression RPAREN'''
    p[0] = p[2]


def p_expression_prop(p):
    '''expression : PROP'''
    p[0] = p[1]


def p_error(p):
    global LAST_PARSE_ERROR

    if p:
        LAST_PARSE_ERROR = (
            f"Unexpected token {p.type}({p.value!r}) "
            f"at position {getattr(p, 'lexpos', None)}"
        )
    else:
        LAST_PARSE_ERROR = "Unexpected end of input"


# =========================
# Lexer and parser
# =========================

lexer = lex.lex()

parser = yacc.yacc(
    write_tables=False,
    debug=False
)


def get_lexer():
    return lexer


# =========================
# Public parsing function
# =========================

def do_parsingCTL(formula):
    global LAST_PARSE_ERROR, LAST_LEX_ERROR

    LAST_PARSE_ERROR = None
    LAST_LEX_ERROR = None

    if formula is None:
        return None

    formula = str(formula).strip()

    try:
        result = parser.parse(formula, lexer=lexer)

        if result is None:
            return None

        print(result)
        return result

    except Exception:
        return None


def get_last_ctl_error():
    return LAST_PARSE_ERROR or LAST_LEX_ERROR or "parse_failed_unknown_reason"


# =========================
# Operator check
# =========================

def verifyCTL(token_name, string):
    """
    Checks whether the input string contains a token of type token_name.

    Important:
    composite operators such as AU, EU, AG, AF, AX are intentionally
    tokenized as:
      AU -> FORALL UNTIL
      EU -> EXIST UNTIL
      AG -> FORALL GLOBALLY
      AF -> FORALL EVENTUALLY
      AX -> FORALL NEXT
    """

    lexer.input(str(string))

    for token in lexer:
        if token.type == token_name:
            return True

    return False