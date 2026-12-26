// Part of readsb, a Mode-S/ADSB/TIS message decoder.
//
// neontests_c.c - the C versions of the demodulator and the conversion under other names, for neontests.c
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.
//
// This file is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

#ifndef DISABLE_DEMOD_NEON
#define DISABLE_DEMOD_NEON
#endif

#define demodulate2400 demodulate2400_c
#define demodulate2400AC demodulate2400AC_c
#define init_converter init_converter_c
#define cleanup_converter cleanup_converter_c

#include "demod_2400.c"
#include "convert.c"

// init_bitsets() uses the settings of the first call, the tests change them
void reset_demodulator_c(void) {
    valid_df_short_bitset = 0;
}
