// Minimal sparse linear algebra: symmetric CSR matrices and a direct sparse
// Cholesky solver (up-looking, as in Tim Davis' CSparse) with a geometric
// nested-dissection ordering. Direct solves matter here: the heat-method step
// relies on tiny values far from the source being computed accurately, which
// an iterative solver would bury in noise.

export class CSR {
  constructor(n, rowPtr, col, val) {
    this.n = n;
    this.rowPtr = rowPtr;
    this.col = col;
    this.val = val;
  }

  /** Build from (row, col, value) triplets, summing duplicates. */
  static fromTriplets(n, rows, cols, vals) {
    const m = rows.length;
    const count = new Int32Array(n + 1);
    for (let k = 0; k < m; k++) count[rows[k] + 1]++;
    for (let i = 0; i < n; i++) count[i + 1] += count[i];
    const next = count.slice(0, n);
    const ci = new Int32Array(m);
    const cv = new Float64Array(m);
    for (let k = 0; k < m; k++) {
      const p = next[rows[k]]++;
      ci[p] = cols[k];
      cv[p] = vals[k];
    }
    // sort each row by column and merge duplicates
    const rowPtr = new Int32Array(n + 1);
    const col = new Int32Array(m);
    const val = new Float64Array(m);
    let nz = 0;
    const idx = [];
    for (let i = 0; i < n; i++) {
      idx.length = 0;
      for (let p = count[i]; p < count[i + 1]; p++) idx.push(p);
      idx.sort((a, b) => ci[a] - ci[b]);
      let last = -1;
      for (const p of idx) {
        if (ci[p] === last) val[nz - 1] += cv[p];
        else {
          col[nz] = ci[p];
          val[nz] = cv[p];
          last = ci[p];
          nz++;
        }
      }
      rowPtr[i + 1] = nz;
    }
    return new CSR(n, rowPtr, col.slice(0, nz), val.slice(0, nz));
  }

  matvec(x, out = new Float64Array(this.n)) {
    const { rowPtr, col, val } = this;
    for (let i = 0; i < this.n; i++) {
      let s = 0;
      for (let p = rowPtr[i]; p < rowPtr[i + 1]; p++) s += val[p] * x[col[p]];
      out[i] = s;
    }
    return out;
  }

  diagonal() {
    const d = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++)
      for (let p = this.rowPtr[i]; p < this.rowPtr[i + 1]; p++) if (this.col[p] === i) d[i] += this.val[p];
    return d;
  }

  /** Copy with values transformed: f(value, row, col). */
  map(f) {
    const val = new Float64Array(this.val.length);
    for (let i = 0; i < this.n; i++)
      for (let p = this.rowPtr[i]; p < this.rowPtr[i + 1]; p++) val[p] = f(this.val[p], i, this.col[p]);
    return new CSR(this.n, this.rowPtr, this.col, val);
  }

  /** a*this + b*diag(d) (d may be a number). */
  addDiagonal(d, a = 1) {
    const rows = [], cols = [], vals = [];
    for (let i = 0; i < this.n; i++) {
      for (let p = this.rowPtr[i]; p < this.rowPtr[i + 1]; p++) {
        rows.push(i); cols.push(this.col[p]); vals.push(a * this.val[p]);
      }
      rows.push(i); cols.push(i); vals.push(typeof d === "number" ? d : d[i]);
    }
    return CSR.fromTriplets(this.n, rows, cols, vals);
  }

  /** Principal submatrix on the given (sorted or not) index list. */
  submatrix(idx) {
    const map = new Int32Array(this.n).fill(-1);
    idx.forEach((g, k) => (map[g] = k));
    const rowPtr = new Int32Array(idx.length + 1);
    const col = [], val = [];
    for (let k = 0; k < idx.length; k++) {
      const i = idx[k];
      for (let p = this.rowPtr[i]; p < this.rowPtr[i + 1]; p++) {
        const j = map[this.col[p]];
        if (j >= 0) { col.push(j); val.push(this.val[p]); }
      }
      rowPtr[k + 1] = col.length;
    }
    return new CSR(idx.length, rowPtr, Int32Array.from(col), Float64Array.from(val));
  }
}

/**
 * Fill-reducing ordering by recursive coordinate bisection: split the vertex set
 * at the median of its longest axis, put the vertices touching the other half
 * (the separator) last, recurse. Near-optimal for surface meshes.
 */
export function nestedDissection(A, coords) {
  const n = A.n;
  const order = new Int32Array(n);
  let pos = 0;
  const side = new Int8Array(n);
  const { rowPtr, col } = A;

  const rec = (set) => {
    if (set.length <= 32) {
      for (const v of set) order[pos++] = v;
      return;
    }
    let best = 0, bestExt = -1;
    for (let a = 0; a < 3; a++) {
      let lo = Infinity, hi = -Infinity;
      for (const v of set) {
        const c = coords[3 * v + a];
        if (c < lo) lo = c;
        if (c > hi) hi = c;
      }
      if (hi - lo > bestExt) { bestExt = hi - lo; best = a; }
    }
    const sorted = Int32Array.from(set).sort((u, v) => coords[3 * u + best] - coords[3 * v + best]);
    const half = sorted.length >> 1;
    for (let k = 0; k < sorted.length; k++) side[sorted[k]] = k < half ? 1 : 2;
    const left = [], right = [], sep = [];
    for (let k = 0; k < sorted.length; k++) {
      const v = sorted[k];
      if (k >= half) { right.push(v); continue; }
      let touches = false;
      for (let p = rowPtr[v]; p < rowPtr[v + 1]; p++) if (side[col[p]] === 2) { touches = true; break; }
      (touches ? sep : left).push(v);
    }
    for (const v of sorted) side[v] = 0;
    rec(left);
    rec(right);
    for (const v of sep) order[pos++] = v;
  };
  rec(Array.from({ length: n }, (_, i) => i));
  return order;
}

/** Sparse Cholesky factorization of a symmetric positive definite CSR matrix. */
export class Cholesky {
  constructor(A, coords) {
    const n = A.n;
    this.n = n;
    const perm = coords ? nestedDissection(A, coords) : Int32Array.from({ length: n }, (_, i) => i);
    const pinv = new Int32Array(n);
    for (let k = 0; k < n; k++) pinv[perm[k]] = k;
    this.perm = perm;

    // C = upper triangle of P A P^T, stored by column (= rows of the lower part).
    const cnt = new Int32Array(n + 1);
    for (let i = 0; i < n; i++)
      for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) {
        const a = pinv[i], b = pinv[A.col[p]];
        if (a <= b) cnt[b + 1]++;
      }
    for (let k = 0; k < n; k++) cnt[k + 1] += cnt[k];
    const Cp = cnt.slice();
    const next = cnt.slice(0, n);
    const Ci = new Int32Array(Cp[n]);
    const Cx = new Float64Array(Cp[n]);
    for (let i = 0; i < n; i++)
      for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) {
        const a = pinv[i], b = pinv[A.col[p]];
        if (a <= b) {
          const q = next[b]++;
          Ci[q] = a;
          Cx[q] = A.val[p];
        }
      }

    // elimination tree
    const parent = new Int32Array(n).fill(-1);
    const ancestor = new Int32Array(n).fill(-1);
    for (let k = 0; k < n; k++)
      for (let p = Cp[k]; p < Cp[k + 1]; p++) {
        let i = Ci[p];
        while (i !== -1 && i < k) {
          const inext = ancestor[i];
          ancestor[i] = k;
          if (inext === -1) parent[i] = k;
          i = inext;
        }
      }

    const s = new Int32Array(n);
    const w = new Int32Array(n).fill(-1);
    const ereach = (k) => {
      let top = n;
      w[k] = k;
      for (let p = Cp[k]; p < Cp[k + 1]; p++) {
        let i = Ci[p];
        if (i > k) continue;
        let len = 0;
        for (; w[i] !== k; i = parent[i]) {
          s[len++] = i;
          w[i] = k;
        }
        while (len > 0) s[--top] = s[--len];
      }
      return top;
    };

    // symbolic: column counts
    const colCount = new Int32Array(n).fill(1);
    for (let k = 0; k < n; k++) for (let t = ereach(k); t < n; t++) colCount[s[t]]++;
    w.fill(-1);
    const Lp = new Int32Array(n + 1);
    for (let k = 0; k < n; k++) Lp[k + 1] = Lp[k] + colCount[k];
    const Li = new Int32Array(Lp[n]);
    const Lx = new Float64Array(Lp[n]);
    const c = Lp.slice(0, n);
    const x = new Float64Array(n);

    for (let k = 0; k < n; k++) {
      let top = ereach(k);
      x[k] = 0;
      for (let p = Cp[k]; p < Cp[k + 1]; p++) if (Ci[p] <= k) x[Ci[p]] += Cx[p];
      let d = x[k];
      x[k] = 0;
      for (; top < n; top++) {
        const i = s[top];
        const lki = x[i] / Lx[Lp[i]];
        x[i] = 0;
        for (let p = Lp[i] + 1; p < c[i]; p++) x[Li[p]] -= Lx[p] * lki;
        d -= lki * lki;
        const p = c[i]++;
        Li[p] = k;
        Lx[p] = lki;
      }
      if (!(d > 0)) throw new Error("Matrix is not positive definite");
      const p = c[k]++;
      Li[p] = k;
      Lx[p] = Math.sqrt(d);
    }
    this.Lp = Lp;
    this.Li = Li;
    this.Lx = Lx;
  }

  get nnz() {
    return this.Lp[this.n];
  }

  solve(b) {
    const { n, perm, Lp, Li, Lx } = this;
    const x = new Float64Array(n);
    for (let k = 0; k < n; k++) x[k] = b[perm[k]];
    for (let j = 0; j < n; j++) {
      x[j] /= Lx[Lp[j]];
      const xj = x[j];
      for (let p = Lp[j] + 1; p < Lp[j + 1]; p++) x[Li[p]] -= Lx[p] * xj;
    }
    for (let j = n - 1; j >= 0; j--) {
      let v = x[j];
      for (let p = Lp[j] + 1; p < Lp[j + 1]; p++) v -= Lx[p] * x[Li[p]];
      x[j] = v / Lx[Lp[j]];
    }
    const out = new Float64Array(n);
    for (let k = 0; k < n; k++) out[perm[k]] = x[k];
    return out;
  }
}

/** Solve A x = b for symmetric positive definite A. */
export function solveSPD(A, b, coords) {
  return new Cholesky(A, coords).solve(b);
}

/** Connected components of the graph of a CSR matrix's sparsity pattern. */
export function connectedComponents(A) {
  const n = A.n;
  const labels = new Int32Array(n).fill(-1);
  let ncomp = 0;
  const stack = [];
  for (let s = 0; s < n; s++) {
    if (labels[s] >= 0) continue;
    labels[s] = ncomp;
    stack.push(s);
    while (stack.length) {
      const i = stack.pop();
      for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) {
        const j = A.col[p];
        if (labels[j] < 0 && A.val[p] !== 0) {
          labels[j] = ncomp;
          stack.push(j);
        }
      }
    }
    ncomp++;
  }
  return { ncomp, labels };
}
