"""Compare the registered Hy4 unrolled kernel against the prior dynamic binary."""
from wavecol_header_production_ab import main
from wavecol_unroll_ab import ARMS, ENGINE

PARENT = '761d8270bad9bd6ed2cedcc883c42c98a8ff5aa3'


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, parent_revision=PARENT)
