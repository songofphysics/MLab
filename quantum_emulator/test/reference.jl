# Independent dense-matrix references, built with `kron` exactly as the manual
# describes (Eqs. (6), (22), (37), (39)). Only usable for small L; the package
# itself never builds these matrices.

const I2 = Matrix{ComplexF64}(I, 2, 2)

# O acting on qubit q of L. Qubit 1 is the least significant bit, so it is the
# *last* factor of the Kronecker product.
function dense_1q(O, q, L)
    ops = [i == q ? ComplexF64.(O) : I2 for i in 1:L]
    return foldl(kron, reverse(ops))
end

# A two-qubit gate on qubits (i, j), from its matrix elements (manual Eq. (39)),
# element by element: no use of the package's index arithmetic.
function dense_2q(U, i, j, L)
    D = 2^L
    M = zeros(ComplexF64, D, D)
    bit(n, q) = (n >> (q - 1)) & 1
    for n in 0:(D - 1), m in 0:(D - 1)
        same = all(bit(n, k) == bit(m, k) for k in 1:L if k != i && k != j)
        same || continue
        M[n + 1, m + 1] = U[2 * bit(n, i) + bit(n, j) + 1, 2 * bit(m, i) + bit(m, j) + 1]
    end
    return M
end

# The Ising Hamiltonian, manual Eq. (22), as a dense matrix.
function dense_ising(L, J, hx, hz; periodic=true)
    Z = ComplexF64[1 0; 0 -1]
    X = ComplexF64[0 1; 1 0]
    H = zeros(ComplexF64, 2^L, 2^L)
    nb = periodic ? L : L - 1
    for i in 1:nb
        j = i == L ? 1 : i + 1
        H -= J * dense_1q(Z, i, L) * dense_1q(Z, j, L)
    end
    for i in 1:L
        H -= hz * dense_1q(Z, i, L) + hx * dense_1q(X, i, L)
    end
    return H
end

random_state(L, B; rng=Random.default_rng()) = (ψ = randn(rng, ComplexF64, 2^L, B); ψ ./ sqrt.(sum(abs2, ψ; dims=1)))

function random_unitary(d; rng=Random.default_rng())
    Q, R = qr(randn(rng, ComplexF64, d, d))
    return Matrix(Q) * Diagonal(sign.(diag(R)))
end
