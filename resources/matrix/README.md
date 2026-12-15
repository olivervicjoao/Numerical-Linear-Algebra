# Matrizes externas — SuiteSparse Matrix Collection

Baixe o formato **Matrix Market (MM)** em cada página, extraia o arquivo `.tar.gz` e coloque apenas a matriz principal `.mtx` no caminho indicado. Os arquivos originais não devem subir para o Git, conforme o enunciado. `inventory.csv` descreve as matrizes locais da campanha; `test_matrix.mtx` é uma pequena matriz sintética de teste, não uma matriz externa.

| Caminho relativo a esta pasta | Fonte |
|---|---|
| SPD/Pres_Poisson.mtx | https://sparse.tamu.edu/ACUSIM/Pres_Poisson |
| SPD/apache1.mtx | https://sparse.tamu.edu/GHS_psdef/apache1 |
| SPD/boneS01.mtx | https://sparse.tamu.edu/Oberwolfach/boneS01 |
| SPD/apache2.mtx | https://sparse.tamu.edu/GHS_psdef/apache2 |
| NSPD/epb1.mtx | https://sparse.tamu.edu/Averous/epb1 |
| NSPD/epb2.mtx | https://sparse.tamu.edu/Averous/epb2 |
| NSPD/epb3.mtx | https://sparse.tamu.edu/Averous/epb3 |
| NSPD/scircuit.mtx | https://sparse.tamu.edu/Hamm/scircuit |

Os experimentos constroem `b = A*1` e usam `x0=0`; não precisam dos arquivos auxiliares de RHS da coleção. Os zeros explícitos de boneS01 são preservados. O Jacobi diagonal é marcado como não aplicável quando a diagonal é ausente ou nula, inclusive na scircuit.
