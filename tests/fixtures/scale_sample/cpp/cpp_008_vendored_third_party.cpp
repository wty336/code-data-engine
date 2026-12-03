/* inflate.c -- zlib decompression
 * Copyright (C) 1995-2013 Jean-loup Gailly and Mark Adler
 */

#include "zutil.h"
#include "inftrees.h"
#include "inflate.h"

int ZEXPORT inflateReset(z_streamp strm) {
  struct inflate_state FAR *state;

  if (strm == Z_NULL || strm->state == Z_NULL) return Z_STREAM_ERROR;
  state = (struct inflate_state FAR *)strm->state;
  strm->total_in = strm->total_out = state->total = 0;
  strm->msg = Z_NULL;
  state->mode = HEAD;
  state->last = 0;
  state->havedict = 0;
  state->dmax = 32768U;
  state->head = Z_NULL;
  state->wsize = 0;
  state->whave = 0;
  state->wnext = 0;
  return Z_OK;
}
