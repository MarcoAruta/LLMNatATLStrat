import re
import ply.lex as lex
import ply.yacc as yacc

MAX_COALITION = 0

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
    'COALITION'
)

# -----------------
# Lexer
# -----------------

t_LPAREN = r'\('
t_RPAREN = r'\)'

# Metto COALITION come funzione per avere controllo pieno
def t_COALITION(t):
    r'<\{((?:\d+,)*\d+)\},\s*(\d+)>'
    return t

def t_AND(t):
    r'&&|\&|∧'
    t.value = 'and'
    return t

def t_OR(t):
    r'\|\||\||∨'
    t.value = 'or'
    return t

def t_NOT(t):
    r'!|¬'
    t.value = '!'
    return t

def t_IMPLIES(t):
    r'->|implies'
    t.value = '->'
    return t

# Se vuoi mantenere anche ">" come implica, lascialo.
# Però è rischioso, perché ">" può creare ambiguità con altre sintassi.
# In generale meglio evitarlo.

reserved = {
    'and': 'AND',
    'or': 'OR',
    'not': 'NOT',
    'u': 'UNTIL',
    'until': 'UNTIL',
    'g': 'GLOBALLY',
    'globally': 'GLOBALLY',
    'always': 'GLOBALLY',
    'x': 'NEXT',
    'next': 'NEXT',
    'f': 'EVENTUALLY',
    'eventually': 'EVENTUALLY',
}

def t_PROP(t):
    r'[A-Za-z_][A-Za-z0-9_]*'
    low = t.value.lower()
    t.type = reserved.get(low, 'PROP')
    return t

t_ignore = ' \t\n\r'

def t_error(t):
    t.lexer.skip(1)

# -----------------
# Grammar
# -----------------

precedence = (
    ('right', 'IMPLIES'),
    ('left', 'OR'),
    ('left', 'AND'),
    ('right', 'NOT'),
)

def p_expression_binary(p):
    '''expression : expression AND expression
                  | expression OR expression
                  | expression IMPLIES expression'''
    p[0] = (p[2], p[1], p[3])

class CoalitionValueError(Exception):
    pass

def p_expression_ternary(p):
    '''expression : COALITION expression UNTIL expression'''
    matches = re.findall(r'\{((?:\d+,)*\d+)\},\s*(\d+)', p[1])
    if matches:
        coalition_values, k_value = matches[0]
        for value in coalition_values.split(','):
            if int(value) > int(MAX_COALITION):
                raise CoalitionValueError(
                    f"Coalition value {value} exceeds maximum of {MAX_COALITION}"
                )
        p[0] = (f"<{{{coalition_values}}}, {k_value}>U", p[2], p[4])

def p_expression_unary(p):
    '''expression : COALITION GLOBALLY expression
                  | COALITION NEXT expression
                  | COALITION EVENTUALLY expression'''
    matches = re.findall(r'\{((?:\d+,)*\d+)\},\s*(\d+)', p[1])
    if matches:
        coalition_values, k_value = matches[0]
        for value in coalition_values.split(','):
            if int(value) > int(MAX_COALITION):
                raise CoalitionValueError(
                    f"Coalition value {value} exceeds maximum of {MAX_COALITION}"
                )
        p[0] = (f"<{{{coalition_values}}}, {k_value}>{p[2]}", p[3])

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
    pass

lexer = lex.lex()
parser = yacc.yacc()

def get_lexer():
    return lexer

def do_parsing(formula, n_agent):
    global MAX_COALITION
    MAX_COALITION = n_agent
    try:
        result = parser.parse(formula)
        print(result)
        return result
    except SyntaxError:
        return None
    except CoalitionValueError:
        return None

def verify(token_name, string):
    lexer.input(string)
    for token in lexer:
        if token.type == token_name and str(token.value) in string:
            return True
    return False

#use example: "formula = "<{1,2}, 5> (a && b) U (c || !d)",
# scritta anche come "('<{1,2},5>U', ('&&', 'a', 'b'), ('||', 'c', ('!', 'd')))"