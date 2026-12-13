"""KataHex vertex names <-> our cells.

KataHex uses 'doubled' hex coordinates in GTP. Its display has columns A..L (no I) and rows 1..11 from the bottom:
    vertex(col, row) = letters(11 + 2*col - (row - 1)) + str(2*row)
Verified on 11x11: black connects top-bottom (= our RED), white left-right (= our BLUE), and the display diagonal
(+1, +1) is adjacent, which matches our neighbours when our row r = display row 11 - r.
"""
GO = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 25 letters, no I
N = 11


def idx_to_letters(i):
    return GO[i] if i < 25 else "A" + GO[i - 25]


def letters_to_idx(s):
    return GO.index(s) if len(s) == 1 else 25 + GO.index(s[1])


def disp_to_vertex(col, row):
    return f"{idx_to_letters(11 + 2 * col - (row - 1))}{2 * row}"


def vertex_to_disp(v):
    v = v.strip().upper()
    k = 0
    while k < len(v) and v[k].isalpha():
        k += 1
    li, num = letters_to_idx(v[:k]), int(v[k:])
    row = num // 2
    return (li - 11 + (row - 1)) // 2, row


def to_vertex(cell):
    """Our (r, c) -> KataHex vertex."""
    r, c = cell
    return disp_to_vertex(c, N - r)


def from_vertex(v):
    """KataHex vertex -> our (r, c)."""
    col, row = vertex_to_disp(v)
    return N - row, col
