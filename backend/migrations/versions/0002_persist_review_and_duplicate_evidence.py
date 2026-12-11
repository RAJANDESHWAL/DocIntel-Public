"""Persist review and duplicate evidence

Revision ID: 0002
Revises: 0001
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the schema changes."""
    op.add_column(
        "documents",
        sa.Column(
            "classification_confidence", sa.Numeric(precision=7, scale=6), nullable=True
        ),
    )
    op.add_column(
        "documents", sa.Column("duplicate_method", sa.String(length=20), nullable=True)
    )
    op.add_column(
        "line_items",
        sa.Column(
            "cell_evidence",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=True,
        ),
    )
    op.add_column(
        "validation_results",
        sa.Column(
            "field_names",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    """Reverse the schema changes."""
    op.drop_column("validation_results", "field_names")
    op.drop_column("line_items", "cell_evidence")
    op.drop_column("documents", "duplicate_method")
    op.drop_column("documents", "classification_confidence")
