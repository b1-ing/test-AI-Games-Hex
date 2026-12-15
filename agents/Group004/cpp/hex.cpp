#include "hex.hpp"

#include <stdexcept>
#include <utility>

namespace hex {

    static constexpr int OFFSETS[6][2] = {{-1, 1}, {0, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, 0}};
    
    //this is from src/Colour.py, maps colours' opposites
    int8_t opposite(int8_t p) { return static_cast<int8_t>(3 - p); }

    UnionFind::UnionFind(){
        for (int i = 0; i < CELLS + 2; ++i) {
            parent[i] = static_cast<int16_t>(i);
            group_size[i] = 1;
        }
    }
    
    int UnionFind::find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void UnionFind::join(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (group_size[a] < group_size[b]) std::swap(a, b);
        parent[b] = static_cast<int16_t>(a);
        group_size[a] = static_cast<int16_t>(group_size[a] + group_size[b]);
    }

    bool UnionFind::is_connected(int a, int b) { return find(a) == find(b); }

    //replaces code in game_state.py
    bool Hex::check_valid_cell(int r, int c){
        return 0 <= r && r < SIZE && 0 <= c && c < SIZE;
    }

    bool Hex::is_valid_move(int r, int c) const {
        if (winner != EMPTY) return false;
        if (!check_valid_cell(r, c)) return false;
        return board[r * SIZE + c] == EMPTY;
    }

    bool Hex::detect_winner(int8_t color) {
        if (color == RED) return p1_groups.is_connected(UnionFind::EDGE1, UnionFind::EDGE2);
        if (color == BLUE) return p2_groups.is_connected(UnionFind::EDGE1, UnionFind::EDGE2);
        throw std::invalid_argument("Player must be red or blue");
    }

    //merged the two red and blue branches of union find into one
    //just uses row for red, column for blue

    void Hex::make_move(int r, int c) {
    if (!is_valid_move(r, c)) throw std::invalid_argument("Illegal move");

    number_of_moves += 1;
    const int cell_id = r * SIZE + c;
    board[cell_id] = current_player;

    UnionFind& groups = (current_player == RED) ? p1_groups : p2_groups;

    //below line replaces mostly identical red/blue branches
    const int line    = (current_player == RED) ? r : c;

    if (line == 0)        groups.join(UnionFind::EDGE1, cell_id);
    if (line == SIZE - 1) groups.join(UnionFind::EDGE2, cell_id);

    for (const auto& off : OFFSETS) {
        const int nr = r + off[0], nc = c + off[1];
        if (check_valid_cell(nr, nc) && board[nr * SIZE + nc] == current_player)
            groups.join(nr * SIZE + nc, cell_id);
    }

    if (detect_winner(current_player)) winner = current_player;
    else current_player = opposite(current_player);

    swap_available = (number_of_moves == 1 && winner == EMPTY);

    //no need to return true
}

Hex Hex::from_board(const int8_t* board, int current_player) {
    if (current_player != RED && current_player != BLUE)
        throw std::invalid_argument("current_player must be 1 (red) or 2 (blue)");
    Hex game;
    for (int i = 0; i < CELLS; ++i) {
        if (board[i] == EMPTY) continue;
        if (board[i] != RED && board[i] != BLUE)
            throw std::invalid_argument("board values must be 0, 1 or 2");
        game.current_player = board[i];
        game.make_move(i / SIZE, i % SIZE);
    }
    game.current_player = static_cast<int8_t>(current_player);
    return game;
}

}  // namespace hex