#pragma once
#include <array>
#include <cstdint>

// hex class defintion
namespace hex {

    // board size
    constexpr int SIZE = 11;
    constexpr int CELLS = SIZE * SIZE;

    constexpr int8_t EMPTY = 0, RED = 1, BLUE = 2;

    int8_t opposite(int8_t p);

    class UnionFind {
        public:
            static constexpr int EDGE1 = CELLS;
            static constexpr int EDGE2 = CELLS + 1;

            UnionFind();
            int find(int x);
            void join(int a, int b);
            bool is_connected(int a, int b);

        private:
            std::array<int16_t, CELLS + 2> parent;
            std::array<int16_t, CELLS + 2> group_size;
    };

    class Hex {
        public:
            //size now at the top as a constant.
            //including swap even though potentially not used?
            std::array<int8_t, CELLS> board{};
            int8_t current_player = RED;
            int8_t winner = EMPTY;
            int number_of_moves = 0;
            bool swap_available = false;

            static bool check_valid_cell(int r, int c);
            static Hex from_board(const int8_t* board, int current_player);
            bool is_valid_move(int r, int c) const;
            bool detect_winner(int8_t color);
            void make_move(int r, int c);               //contains make_move now
            void swap();
            
        
        private:
            UnionFind p1_groups;
            UnionFind p2_groups;
    };

}