"use client";

import { useState, useMemo } from "react";
import { ChevronLeft, ChevronRight, Search, Columns3 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

interface PaginatedDataTableProps {
  data: Record<string, unknown>[];
  pageSize?: number;
  maxHeight?: string;
  searchable?: boolean;
  columnToggle?: boolean;
}

export function PaginatedDataTable({
  data,
  pageSize: initialPageSize = 10,
  maxHeight = "400px",
  searchable = false,
  columnToggle = false,
}: PaginatedDataTableProps) {
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(initialPageSize);
  const [search, setSearch] = useState("");
  const [hiddenColumns, setHiddenColumns] = useState<Set<string>>(new Set());

  const allColumns = useMemo(
    () => Object.keys(data[0] ?? {}),
    [data]
  );

  const visibleColumns = useMemo(
    () => allColumns.filter((c) => !hiddenColumns.has(c)),
    [allColumns, hiddenColumns]
  );

  const filteredData = useMemo(() => {
    if (!search.trim()) return data;
    const q = search.toLowerCase();
    return data.filter((row) =>
      visibleColumns.some((col) =>
        String(row[col] ?? "").toLowerCase().includes(q)
      )
    );
  }, [data, search, visibleColumns]);

  const totalPages = Math.max(1, Math.ceil(filteredData.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const start = safePage * pageSize;
  const pageData = filteredData.slice(start, start + pageSize);

  const isFiltered = search.trim().length > 0 && filteredData.length !== data.length;

  function toggleColumn(col: string) {
    setHiddenColumns((prev) => {
      const next = new Set(prev);
      if (next.has(col)) {
        next.delete(col);
      } else if (visibleColumns.length > 1) {
        next.add(col);
      }
      return next;
    });
  }

  return (
    <div className="space-y-2">
      {/* Controls row */}
      {(searchable || columnToggle) && (
        <div className="flex items-center gap-2 px-1">
          {searchable && (
            <div className="relative flex-1 max-w-[240px]">
              <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-muted-foreground" />
              <Input
                value={search}
                onChange={(e) => { setSearch(e.target.value); setPage(0); }}
                placeholder="Search rows..."
                className="h-7 pl-8 text-xs"
              />
            </div>
          )}
          {columnToggle && (
            <Popover>
              <PopoverTrigger asChild>
                <Button variant="outline" size="sm" className="h-7 px-2 text-xs gap-1">
                  <Columns3 size={12} />
                  Columns
                </Button>
              </PopoverTrigger>
              <PopoverContent className="w-48 p-2" align="end">
                <div className="space-y-1 max-h-[200px] overflow-y-auto">
                  {allColumns.map((col) => (
                    <label
                      key={col}
                      className="flex items-center gap-2 text-xs cursor-pointer hover:bg-accent rounded px-1 py-0.5"
                    >
                      <input
                        type="checkbox"
                        checked={!hiddenColumns.has(col)}
                        onChange={() => toggleColumn(col)}
                        className="rounded"
                      />
                      <span className="truncate">{col}</span>
                    </label>
                  ))}
                </div>
              </PopoverContent>
            </Popover>
          )}
        </div>
      )}

      {/* Table */}
      <div className="overflow-x-auto border rounded-lg" style={{ maxHeight }}>
        <Table>
          <TableHeader>
            <TableRow>
              {visibleColumns.map((col) => (
                <TableHead key={col} className="text-xs font-medium whitespace-nowrap">
                  {col}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {pageData.length === 0 ? (
              <TableRow>
                <TableCell colSpan={visibleColumns.length} className="text-center text-xs text-muted-foreground py-8">
                  No matching rows
                </TableCell>
              </TableRow>
            ) : (
              pageData.map((row, i) => (
                <TableRow key={`row-${start + i}`}>
                  {visibleColumns.map((col) => (
                    <TableCell key={`cell-${start + i}-${col}`} className="text-xs py-1.5 max-w-[200px] truncate">
                      {String(row[col] ?? "")}
                    </TableCell>
                  ))}
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>

      {/* Pagination footer */}
      <div className="flex items-center justify-between px-1 text-xs text-muted-foreground">
        <span>
          Showing {filteredData.length === 0 ? 0 : start + 1}-{Math.min(start + pageSize, filteredData.length)} of {filteredData.length} rows
          {isFiltered && ` (${data.length - filteredData.length} filtered)`}
        </span>
        <div className="flex items-center gap-2">
          <Select
            value={String(pageSize)}
            onValueChange={(v) => { setPageSize(Number(v)); setPage(0); }}
          >
            <SelectTrigger size="sm" className="h-7 w-[70px] text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="10">10</SelectItem>
              <SelectItem value="25">25</SelectItem>
              <SelectItem value="50">50</SelectItem>
            </SelectContent>
          </Select>
          <div className="flex items-center gap-1">
            <Button
              variant="outline"
              size="icon"
              className="h-7 w-7"
              disabled={safePage === 0}
              onClick={() => setPage(safePage - 1)}
            >
              <ChevronLeft size={14} />
            </Button>
            <span className="min-w-[60px] text-center">
              {safePage + 1} / {totalPages}
            </span>
            <Button
              variant="outline"
              size="icon"
              className="h-7 w-7"
              disabled={safePage >= totalPages - 1}
              onClick={() => setPage(safePage + 1)}
            >
              <ChevronRight size={14} />
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
