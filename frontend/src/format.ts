import type { DocumentStatus } from './api'

export const STATUS_LABELS: Record<DocumentStatus, string> = {
  queued: 'Queued', processing: 'Processing', needs_review: 'Needs review',
  approved: 'Approved', failed: 'Failed',
}

const aliases: Record<string, string> = {
  vendor_gstin: 'Vendor GSTIN',
  customer_gstin: 'Customer GSTIN',
  cgst: 'CGST', sgst: 'SGST', igst: 'IGST', utgst: 'UTGST',
  cgst_rate: 'CGST rate', sgst_rate: 'SGST rate', igst_rate: 'IGST rate', utgst_rate: 'UTGST rate',
  gst_breakdown: 'GST breakdown',
  vendor_gstin_format: 'Vendor GSTIN format', vendor_gstin_checksum: 'Vendor GSTIN checksum',
  customer_gstin_format: 'Customer GSTIN format', customer_gstin_checksum: 'Customer GSTIN checksum',
  total_arithmetic: 'Total arithmetic',
}

export function labelOf(key: string): string {
  if (aliases[key]) return aliases[key]
  return key.charAt(0).toUpperCase() + key.slice(1).replaceAll('_', ' ')
}

export function percent(value: string): string {
  return Math.round(Number(value) * 100) + '%'
}

export function fileSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB'
  return bytes >= 1024 ? Math.round(bytes / 1024) + ' KB' : bytes + ' B'
}

export function displayDate(date: string): string {
  return new Intl.DateTimeFormat(undefined, {
    day: 'numeric', month: 'short', year: 'numeric',
  }).format(new Date(date))
}
