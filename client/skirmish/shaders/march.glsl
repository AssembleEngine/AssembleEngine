// Places along the eye's ray for a march through plasma that hold still as
// the eye comes nearer. A whole number of steps shared over the ray would
// move them all, and show other noise at once, whenever it changed.
//
// The places are `step` apart from an anchor, `step` a power of two. Between
// one power and the next the odd ones fade: their share of the ray goes to
// the even ones, which are the next power's.
struct March {
    float anchor, step, odd; // how much of an even one's share an odd one has
    float from, to;
    int first, last;
};

// From `from` to `to`, at about `count` places (up to 1.5 times that).
March marchOver(float anchor, float from, float to, float count) {
    March m;
    float want = 1.4142 * max(to - from, 1e-5) / count;
    m.step = exp2(floor(log2(want)));
    m.odd = clamp(2.0 - want / m.step, 0.0, 1.0);
    m.anchor = anchor;
    m.from = from;
    m.to = to;
    m.first = int(floor((from - anchor) / m.step));
    m.last = to > from ? int(ceil((to - anchor) / m.step)) : m.first - 1;
    return m;
}

// The place `k`, from `first` to `last`, and how long a piece of the ray it
// stands for; 0: none.
float marchAt(March m, int k, out float dt) {
    float at = m.anchor + float(k) * m.step;
    float reach = 0.5 * m.step * ((k & 1) == 0 ? 2.0 - m.odd : m.odd);
    float a = max(at - reach, m.from), b = min(at + reach, m.to);
    dt = max(b - a, 0.0);
    return clamp(at, m.from, m.to);
}
